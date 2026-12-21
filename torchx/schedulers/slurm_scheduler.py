#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""
This contains the TorchX Slurm scheduler which can be used to run TorchX
components on a Slurm cluster.
"""

import csv
import functools
import json
import logging
import os.path
import shlex
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from subprocess import PIPE, CalledProcessError
from typing import TYPE_CHECKING, Any, Iterable, List, Mapping

import torchx
from torchx.schedulers.api import (
    DescribeAppResponse,
    ListAppResponse,
    Scheduler,
    Stream,
    StructuredOpts,
    filter_regex,
    split_lines_iterator,
)
from torchx.schedulers.local_scheduler import LogIterator
from torchx.specs import (
    NONE,
    AppDef,
    AppDryRunInfo,
    AppState,
    CfgVal,
    ReplicaStatus,
    Resource,
    Role,
    RoleStatus,
    macros,
    runopts,
)
from torchx.workspace.api import MultiWorkspaceMixin, WorkspaceMixin
from torchx.workspace.dir_workspace import DirWorkspaceMixin
from torchx.workspace.docker_workspace import DockerWorkspaceMixin

if TYPE_CHECKING:
    from docker import DockerClient

SLURM_JOB_DIRS = ".torchxslurmjobdirs"

SLURM_STATES: Mapping[str, AppState] = {
    "BOOT_FAIL": AppState.FAILED,
    "CANCELLED": AppState.CANCELLED,
    "COMPLETED": AppState.SUCCEEDED,
    "DEADLINE": AppState.FAILED,
    "FAILED": AppState.FAILED,
    "NODE_FAIL": AppState.FAILED,
    "OUT_OF_MEMORY": AppState.FAILED,
    "PENDING": AppState.PENDING,
    "PREEMPTED": AppState.FAILED,
    "RUNNING": AppState.RUNNING,
    "REQUEUED": AppState.PENDING,
    "RESIZING": AppState.PENDING,
    "REVOKED": AppState.FAILED,
    "SUSPENDED": AppState.PENDING,
    "TIMEOUT": AppState.FAILED,
}


def appstate_from_slurm_state(slurm_state: str) -> AppState:
    return SLURM_STATES.get(slurm_state, AppState.UNKNOWN)


def _aggregate_job_state(states: Iterable[AppState]) -> AppState:
    # Runner.wait must keep polling until every component is terminal.
    # Once all have finished, a failure takes precedence over cancellation.
    priority = (
        AppState.RUNNING,
        AppState.PENDING,
        AppState.UNKNOWN,
        AppState.FAILED,
        AppState.CANCELLED,
        AppState.SUCCEEDED,
    )
    return min(states, key=priority.index, default=AppState.UNKNOWN)


def _primary_state(value: object) -> AppState:
    # Both commands report a string on older Slurm and a list on newer releases.
    if isinstance(value, list):
        value = value[0] if value else None
    return appstate_from_slurm_state(str(value))


def get_appstate_from_job(job: dict[str, object]) -> AppState:
    return _primary_state(job.get("job_state"))


def _squeue_het_job_id(job: dict[str, Any]) -> int | None:
    het = job.get("het_job_id")
    if isinstance(het, dict) and het.get("set"):
        return het.get("number")
    return None


def _slurm_target(app_id: str) -> tuple[str, list[str]]:
    """Resolve a job to a single cluster for queue, accounting and cancellation."""
    job_id, _, cluster = app_id.partition(";")
    cluster = cluster or os.environ.get("SLURM_CLUSTERS", "")
    # A bare ID can refer to unrelated jobs on different clusters. Never
    # send scancel to a cluster list based on a single job's status.
    if "," in cluster or cluster.lower() in ("all", "-1"):
        raise ValueError("Specify a single Slurm cluster as 'job_id;cluster'")
    return job_id, [f"--clusters={cluster}"] if cluster else []


def _list_jobs(
    jobs: list[dict[str, Any]], *, accounting: bool
) -> list[ListAppResponse]:
    """List each heterogeneous job once, aggregating its reported components."""
    apps: list[ListAppResponse] = []
    groups: dict[str, ListAppResponse] = {}
    # Local allocation numbers are not unique across clusters. Preserve bare
    # IDs for a default single-cluster listing, including sites without slurmdbd.
    qualify = (
        bool(os.environ.get("SLURM_CLUSTERS"))
        or len({job.get("cluster") for job in jobs}) > 1
    )
    for job in jobs:
        job_id = job["job_id"]
        if accounting:
            leader = (job.get("het") or {}).get("job_id")
            state = _primary_state(job["state"]["current"])
            name = ""
        else:
            leader = _squeue_het_job_id(job)
            state = get_appstate_from_job(job)
            name = job["name"]

        app_id = str(leader if leader and leader > 0 else job_id)
        if qualify and (cluster := job.get("cluster")):
            app_id = f"{app_id};{cluster}"
        if not leader or leader <= 0:
            apps.append(ListAppResponse(app_id=app_id, state=state, name=name))
            continue

        # Components can arrive before their leader, or remain after it leaves
        # the queue. Only the leader supplies the application's display name.
        app = groups.get(app_id)
        if app is None:
            app = ListAppResponse(app_id=app_id, state=state)
            groups[app_id] = app
            apps.append(app)
        else:
            app.state = _aggregate_job_state((app.state, state))
        if job_id == leader:
            app.name = name
    return apps


@functools.cache
def version() -> tuple[int, int]:
    """
    Uses ``sinfo --version`` to get the slurm version. If the command fails, it
    assumes the version is ``slurm 24.05.8``. The result is cached for the
    lifetime of the process (the cluster's slurm version does not change
    between calls).

    Returns:
    -------
        Tuple[int, int] slurm version as a tuple of ints (major, minor).
    """

    cmd = ["sinfo", "--version"]
    try:
        out = subprocess.check_output(cmd, stderr=PIPE, encoding="utf-8")
    except (CalledProcessError, FileNotFoundError):
        out = "slurm 24.05.8"
        warnings.warn(
            f"Error running: `{' '.join(cmd)}` to get SLURM version. Are you running outside the "
            "cluster's login or head node? This typically happens when running in `--dryrun`"
            " mode. Assuming version is `slurm 24.05.8`.",
            RuntimeWarning,
            stacklevel=2,
        )

    # sinfo --version returns in the form "slurm 24.1.0" (tolerate trailing
    # tokens like "slurm 24.1.0 rev1")
    version_literal = out.split()[1]
    major, minor = [int(v) for v in version_literal.split(".")[:2]]

    return (major, minor)


def _should_use_gpus_per_node_from_version() -> bool:
    """
    Determine whether to use gpus-per-node based on automatically detected slurm version.

    Change Reference: https://github.com/SchedMD/slurm/blob/master/CHANGELOG/slurm-24.11.md
    > select/linear - Reject jobs asking for GRES per job|socket|task or cpus|mem per GRES.

    Returns:
        ``True`` in slurm ``version>=24.11.0``, ``False`` otherwise.
    """

    slurm_24_11_0 = (24, 11)
    slurm_version = version()

    return slurm_version[0] > slurm_24_11_0[0] or (  # Major version is greater
        slurm_version[0] == slurm_24_11_0[0] and slurm_version[1] >= slurm_24_11_0[1]
    )  # Major version is equal and minor version is greater or equal


log: logging.Logger = logging.getLogger(__name__)


def _apply_app_id_env(s: str) -> str:
    """
    _apply_app_id_env escapes the argument and substitutes in the macros.app_id with
    a shell expression that fills in SLURM_JOB_ID from env.
    """
    escaped_parts = [shlex.quote(part) for part in s.split(macros.app_id)]
    return '"$SLURM_JOB_ID"'.join(escaped_parts)


@dataclass
class SlurmOpts(StructuredOpts):
    """Typed configuration options for SlurmScheduler."""

    account: str | None = None
    """The account to use for the slurm job."""

    partition: str | None = None
    """The partition to run the job in."""

    time: str | None = None
    """The maximum time the job is allowed to run for. Formats: "minutes",
    "minutes:seconds", "hours:minutes:seconds", "days-hours",
    "days-hours:minutes" or "days-hours:minutes:seconds"
    """

    comment: str | None = None
    """Comment to set on the slurm job."""

    constraint: str | None = None
    """Constraint to use for the slurm job."""

    mail_user: str | None = field(default=None, metadata={"cfg_key": "mail-user"})
    """User to mail on job end."""

    mail_type: str | None = field(default=None, metadata={"cfg_key": "mail-type"})
    """What events to mail users on."""

    job_dir: str | None = None
    """The directory to place the job script, logs and, with the ``dir``
    workspace builder (the default), the workspace copy; that builder
    requires it not to exist yet, any other case creates it if missing.
    To enable log iteration, jobs will be tracked in
    ``.torchxslurmjobdirs``."""

    qos: str | None = None
    """Quality of Service (QoS) to assign to the job."""


@dataclass
class SlurmReplicaRequest:
    """
    Holds parameters for a single replica running on slurm and can be materialized down to a bash script.
    """

    name: str
    entrypoint: str
    args: list[str]
    srun_opts: dict[str, str]
    sbatch_opts: dict[str, str | None]
    env: dict[str, str]

    @classmethod
    def from_role(
        cls,
        name: str,
        role: Role,
        cfg: SlurmOpts,
        nomem: bool,
        container_image: str | None = None,
    ) -> "SlurmReplicaRequest":
        """
        ``from_role`` creates a SlurmReplicaRequest for the specific role and
        name. *container_image*, when given, is passed to ``srun`` as
        ``--container-image`` so the cluster's container plugin runs the
        replica inside it.
        """
        sbatch_opts: dict[str, str | None] = {
            "requeue": None,
        }
        # sbatch options that apply per heterogeneous job group
        group_opts = {
            "partition": cfg.partition,
            "time": cfg.time,
            "constraint": cfg.constraint,
            "qos": cfg.qos,
        }
        for k, v in group_opts.items():
            if v is not None:
                sbatch_opts[k] = str(v)
        sbatch_opts.setdefault("ntasks-per-node", "1")
        resource = role.resource

        if resource != NONE:
            if resource.cpu > 0:
                sbatch_opts.setdefault("cpus-per-task", str(resource.cpu))
            if not nomem and resource.memMB > 0:
                sbatch_opts.setdefault("mem", str(resource.memMB))
            if resource.gpu > 0:
                # Use smart GPU allocation based on automatically detected Slurm version
                if _should_use_gpus_per_node_from_version():
                    sbatch_opts.setdefault("gpus-per-node", str(resource.gpu))
                else:
                    sbatch_opts.setdefault("gpus-per-task", str(resource.gpu))
                    sbatch_opts.setdefault("ntasks", "1")

        srun_opts = {
            "output": f"slurm-{macros.app_id}-{name}.out",
            "error": f"slurm-{macros.app_id}-{name}.err",
            # kill workers N seconds after first task exits
            "wait": "60",
            # kill workers after one exits with an error
            "kill-on-bad-exit": "1",
        }
        if container_image is not None:
            srun_opts["container-image"] = container_image

        return cls(
            name=name,
            entrypoint=role.entrypoint,
            args=list(role.args),
            sbatch_opts=sbatch_opts,
            srun_opts=srun_opts,
            env=dict(role.env),
        )

    def _opts_to_strs(self, opts: Mapping[str, str | None]) -> list[str]:
        out = []
        for key, value in opts.items():
            if value is not None:
                out.append(f"--{key}={value}")
            else:
                out.append(f"--{key}")
        return out

    def materialize(self) -> tuple[list[str], list[str]]:
        """
        materialize returns the sbatch and srun groups for this role. They
        should be combined using `:` per slurm heterogenous groups.
        """
        sbatch_args = [
            f"--job-name={self.name}",
        ] + self._opts_to_strs(self.sbatch_opts)
        srun_args = self._opts_to_strs(self.srun_opts)

        if len(self.env) > 0:
            kvs = [f"{key}={value}" for key, value in self.env.items()]
            srun_args += ["--export=ALL," + ",".join(kvs)]

        srun_group = srun_args + [self.entrypoint] + self.args
        srun_group = [_apply_app_id_env(arg) for arg in srun_group]

        return sbatch_args, srun_group


@dataclass
class SlurmBatchRequest:
    """
    Holds parameters used to launch a slurm job via sbatch.
    """

    cmd: list[str]
    replicas: dict[str, SlurmReplicaRequest]
    job_dir: str | None
    max_retries: int
    #: what :py:meth:`SlurmScheduler.schedule` pushes before ``sbatch``: the
    #: ``docker`` workspace builder's ``(name, images)``; ``None`` when nothing
    #: was built into an image
    images_to_push: tuple[str, Any] | None = None

    def materialize(self) -> str:
        """
        materialize returns the contents of the script that can be passed to
        sbatch to run the job.
        """

        sbatch_groups = []
        srun_groups = []
        for i, replica in enumerate(self.replicas.values()):
            if i > 0:
                srun_groups.append(":\\\n    ")

            sbatch_group, srun_group = replica.materialize()
            sbatch_groups.append(" ".join(sbatch_group))
            srun_groups += srun_group

        sbatch_opts = "#SBATCH hetjob\n".join(
            f"#SBATCH {group}\n" for group in sbatch_groups
        )
        cmd = " ".join([shlex.quote(arg) for arg in self.cmd])
        script = f"""#!/bin/bash
#
# Generated by TorchX {torchx.__version__}
# Run with: {cmd}
#
{sbatch_opts}
set -evx

export PYTHONUNBUFFERED=1
export SLURM_UNBUFFEREDIO=1
export TORCHX_MAX_RETRIES={self.max_retries}

set +e
srun {" ".join(srun_groups)}
exitcode=$?
set -e

echo "job exited with code $exitcode"
if [ $exitcode -ne 0 ]; then
    if [ "$TORCHX_MAX_RETRIES" -gt "${{SLURM_RESTART_COUNT:-0}}" ]; then
        scontrol requeue "$SLURM_JOB_ID"
    fi
    exit $exitcode
fi
"""
        return script

    def __repr__(self) -> str:
        return f"""{" ".join(self.cmd + ["$SBATCH_SCRIPT"])}

#----------------
# SBATCH_SCRIPT
#----------------
{self.materialize()}"""


class SlurmScheduler(MultiWorkspaceMixin, Scheduler[SlurmOpts]):
    """
    SlurmScheduler is a TorchX scheduling interface to slurm. TorchX expects
    that slurm CLI tools are locally installed and job accounting is enabled.

    Each app def is scheduled using a heterogenous job via sbatch.
    Each replica of each role has a unique shell script generated with it's
    resource allocations and args and then sbatch is used to launch all of them
    together.

    Logs are available in combined form via ``torchx log``, the programmatic API
    as well as in the job launch directory as
    ``slurm-<jobid>-<role>-<replica_id>.out``. If TorchX is running in a
    different directory than where the job was created the logs won't be able to
    be found.

    When Slurm returns a cluster name, the handle includes it. Quote such
    handles at the shell, for example ``torchx status 'slurm://user/204;west'``.
    Multi-cluster listings retain the cluster name to distinguish equal job IDs.
    When SLURM_CLUSTERS selects multiple clusters, use a qualified handle
    for each job. A bare ID can match unrelated jobs on different clusters.

    Some of the config options passed to it are added as SBATCH arguments to each
    replica. See https://slurm.schedmd.com/sbatch.html#SECTION_OPTIONS for info
    on the arguments.

    Slurm jobs inherit the currently active ``conda`` or ``virtualenv`` and run
    in the current working directory. This matches the behavior of the
    ``local_cwd`` scheduler.

    For more info see:

    * https://slurm.schedmd.com/sbatch.html
    * https://slurm.schedmd.com/heterogeneous_jobs.html

    .. code-block:: bash

        $ torchx run --scheduler slurm utils.echo --msg hello
        slurm://torchx_user/1234
        $ torchx status slurm://torchx_user/1234
        $ less slurm-1234.out
        ...

    **Config Options**

    .. runopts::
        class: torchx.schedulers.slurm_scheduler.create_scheduler

    **Compatibility**

    .. compatibility::
        type: scheduler
        features:
            cancel: true
            logs: true
            distributed: true
            describe: |
                Partial support. SlurmScheduler will return job and replica
                status but does not provide the complete original AppSpec.
            workspaces: |
                Two builders, picked with the ``workspace_type`` run option.
                ``dir`` (the default) copies the workspace into ``job_dir`` when
                that option is set. ``docker`` builds a patched image, pushes
                it to ``image_repo`` and runs every replica through the
                cluster's container plugin (``srun --container-image``).
            mounts: false
            elasticity: false

    If a partition has less than 1GB of RealMemory configured we disable memory
    requests to workaround https://github.com/aws/aws-parallelcluster/issues/2198.
    """

    def __init__(
        self, session_name: str, docker_client: "DockerClient | None" = None
    ) -> None:
        # NOTE: make sure any new init options are supported in create_scheduler(...)
        super().__init__("slurm", session_name)
        # the first builder is the default, so `dir` keeps the job-dir
        # behaviour every existing caller relies on
        self._workspace_builders: dict[str, WorkspaceMixin[Any]] = {
            "dir": DirWorkspaceMixin(),
            "docker": DockerWorkspaceMixin(docker_client=docker_client),
        }

    def workspace_builders(self) -> Mapping[str, WorkspaceMixin[Any]]:
        return self._workspace_builders

    def _run_opts(self) -> runopts:
        return SlurmOpts.as_runopts()

    def schedule(self, dryrun_info: AppDryRunInfo[SlurmBatchRequest, SlurmOpts]) -> str:
        req = dryrun_info.request
        if req.images_to_push is not None:
            self.push_images(req.images_to_push)
        job_dir = req.job_dir
        if job_dir is not None:
            # the `dir` workspace builder creates it; any other builder, or no
            # workspace at all, leaves that to us
            os.makedirs(job_dir, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(job_dir or tmpdir, "torchx-sbatch.sh")
            # build the final argv locally; appending to `req.cmd` would make
            # a retried `schedule(dryrun_info)` pass sbatch two scripts
            cmd = list(req.cmd)
            if job_dir is not None:
                cmd += [f"--chdir={job_dir}"]
            cmd += [path]
            script = req.materialize()

            with open(path, "w") as f:
                f.write(script)

            p = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
            job_id = p.stdout.decode("utf-8").strip()

            if job_dir is not None:
                _save_job_dir(job_id, job_dir)

            return job_id

    def _partition_memmb(self, partition: str | None) -> int | None:
        """
        _partition_memmb returns the memory allocation for the given partition
        or the default partition if none is specified.
        """
        try:
            p = subprocess.run(
                ["sinfo", "--format", "%P,%m", "--noconvert"],
                stdout=subprocess.PIPE,
            )
        except FileNotFoundError:
            return None
        if p.returncode != 0:
            return None
        output = p.stdout.decode("utf-8").strip().split("\n")
        if len(output) <= 1:
            return None

        reader = csv.DictReader(output, delimiter=",")
        for row in reader:
            part = row.get("PARTITION")
            mem = row.get("MEMORY")
            if part is None or mem is None:
                continue
            default = "*" in part
            part = part.strip("*")
            memmb = int(mem.strip("M+"))
            if part == partition or (partition is None and default):
                return memmb
        return None

    def _submit_dryrun(
        self, app: AppDef, cfg: SlurmOpts
    ) -> AppDryRunInfo[SlurmBatchRequest, SlurmOpts]:
        # check if the partition has at least 1GB memory, if we're not sure,
        # default to using memory allocations
        memmb = self._partition_memmb(cfg.partition)
        nomem = memmb is not None and memmb <= 1000

        # with the `docker` builder every role's image is a container image:
        # local builds are pushed first and each replica runs inside its image
        # through the cluster's container plugin
        _, builder = self.workspace_builder(cfg)
        containerized = isinstance(builder, DockerWorkspaceMixin)
        images_to_push = self.dryrun_push_images(app, cfg)

        replicas = {}
        for role in app.roles:
            for replica_id in range(role.num_replicas):
                values = macros.Values(
                    img_root="" if containerized else role.image,
                    app_id=macros.app_id,
                    replica_id=str(replica_id),
                    rank0_env="SLURM_JOB_NODELIST_HET_GROUP_0",
                )
                name = f"{role.name}-{replica_id}"
                replica_role = values.apply(role)
                replicas[name] = SlurmReplicaRequest.from_role(
                    name,
                    replica_role,
                    cfg,
                    nomem=nomem,
                    container_image=replica_role.image if containerized else None,
                )
        cmd = ["sbatch", "--parsable"]

        # sbatch options that apply once to the whole job
        job_opts = {
            "comment": cfg.comment,
            "mail-user": cfg.mail_user,
            "mail-type": cfg.mail_type,
            "account": cfg.account,
        }
        for k, v in job_opts.items():
            if v is not None:
                cmd += [f"--{k}={v}"]

        req = SlurmBatchRequest(
            cmd=cmd,
            replicas=replicas,
            job_dir=cfg.job_dir,
            max_retries=min(role.max_retries for role in app.roles),
            images_to_push=images_to_push,
        )

        return AppDryRunInfo(req, repr)

    def _validate(self, app: AppDef, scheduler: str, cfg: Mapping[str, CfgVal]) -> None:
        # Skip validation step for slurm
        pass

    def _cancel_existing(self, app_id: str) -> None:
        job_id, cluster_args = _slurm_target(app_id)
        subprocess.run(["scancel", *cluster_args, job_id], check=True)

    def describe(self, app_id: str) -> DescribeAppResponse | None:
        # Once a job leaves the controller, squeue can return no rows or
        # an invalid job ID error. Try accounting if the cluster supports it.
        try:
            if desc := self._describe_squeue(app_id):
                return desc
        except CalledProcessError as e:
            log.info(
                "unable to get job info for `%s` with `squeue` (%s), trying `sacct`",
                app_id,
                e.stderr,
            )
        return self._describe_sacct(app_id)

    def _describe_sacct(self, app_id: str) -> DescribeAppResponse | None:
        # NOTE: Handles multiple job ID formats due to SLURM version differences.
        # Different clusters use heterogeneous (+) vs regular (.) job ID formats.
        allocation_id, cluster_args = _slurm_target(app_id)
        try:
            output = subprocess.check_output(
                ["sacct", "--parsable2", *cluster_args, "-j", allocation_id],
                stderr=PIPE,
                # A user's report format can omit fields needed to group components.
                env={**os.environ, "SACCT_FORMAT": "JobID,State,JobName"},
                encoding="utf-8",
            ).split("\n")
        except CalledProcessError as e:
            log.info(
                "unable to get job info for `{}` with `sacct` ({})".format(
                    app_id, e.stderr
                )
            )
            return None

        if len(output) <= 1:
            return None

        reader = csv.DictReader(output, delimiter="|")

        roles = {}
        roles_statuses = {}
        messages: dict[AppState, str] = {}
        for row in reader:
            # Handle both "+" (heterogeneous) and "." (regular) job ID formats
            job_id_full = row["JobID"]

            # Split on both "+" and "." to handle different SLURM configurations
            if "+" in job_id_full:
                job_id, *parts = job_id_full.split("+")
                is_subjob = len(parts) > 0 and "." in parts[0]
            else:
                job_id, *parts = job_id_full.split(".")
                is_subjob = len(parts) > 0

            if job_id != allocation_id:
                continue

            if is_subjob:
                # we only care about the main job not the child jobs (.batch, .0, etc.)
                continue

            msg = row["State"]
            # Remove truncation indicator (CANCELLED+) and extract base state from verbose formats
            state = msg.split()[0].rstrip("+")
            replica_state = appstate_from_slurm_state(state)
            messages.setdefault(replica_state, msg)

            role, _, replica_id = row["JobName"].rpartition("-")
            if not role or not replica_id.isdecimal():
                # A renamed component still contributes its state above.
                continue
            if role not in roles:
                roles[role] = Role(name=role, num_replicas=0, image="")
                roles_statuses[role] = RoleStatus(role, [])
            roles[role].num_replicas += 1
            roles_statuses[role].replicas.append(
                ReplicaStatus(
                    id=int(replica_id), role=role, state=replica_state, hostname=""
                ),
            )

        app_state = _aggregate_job_state(messages)
        return DescribeAppResponse(
            app_id=app_id,
            roles=list(roles.values()),
            roles_statuses=list(roles_statuses.values()),
            state=app_state,
            msg=messages.get(app_state, ""),
        )

    @staticmethod
    def _squeue_fallback_hostname(
        job: dict[str, Any], job_resources: dict[str, Any] | None
    ) -> str:
        """Hostname when there is no allocation to inspect."""
        if job_resources is None:
            # SLURM 24.11.5+ returns job_resources=None for pending jobs
            # (issue #1101): check top-level fields
            return job.get("nodes") or job.get("scheduled_nodes") or ""
        # NOTE: torchx launched jobs point to exactly one host; otherwise,
        # scheduled_nodes could be a node list expression
        # (eg. 'slurm-compute-node[0-20,21,45-47]')
        hostname = job_resources.get("scheduled_nodes", "")
        if not hostname and "nodes" in job_resources:
            nodes_info = job_resources.get("nodes", {})
            if isinstance(nodes_info, dict):
                hostname = nodes_info.get("list", "")
        return hostname

    @staticmethod
    def _squeue_allocated_nodes(
        job_resources: dict[str, Any],
    ) -> list[tuple[str, Resource | None]]:
        """Normalizes the three squeue node-allocation formats to
        ``(hostname, resource)`` pairs (resource ``None`` when the format
        carries no per-node resource data)."""
        nodes_data = job_resources.get("nodes", {})
        if isinstance(nodes_data, dict) and isinstance(
            nodes_data.get("allocation"), list
        ):
            # SLURM 24.11+ format: nodes.allocation is a list
            return [
                (
                    node_info["name"],
                    Resource(
                        cpu=int(node_info["cpus"]["used"]),
                        memMB=int(node_info["memory"]["allocated"]) // 1024,
                        gpu=-1,
                    ),
                )
                for node_info in nodes_data["allocation"]
            ]
        if isinstance(job_resources.get("allocated_nodes"), list):
            # Legacy format: allocated_nodes is a list
            # NOTE: we expect resource specs for all the nodes to be the same
            # NOTE: use allocated (not used/requested) memory since users may
            #  only specify --cpu, in which case slurm uses the (system)
            #  configured {mem-per-cpu} * {cpus} to allocate memory.
            # NOTE: getting gpus is tricky because it modeled as a
            #  trackable-resource or not configured at all
            return [
                (
                    node_info["nodename"],
                    Resource(
                        cpu=int(node_info["cpus_used"]),
                        memMB=int(node_info["memory_allocated"]),
                        gpu=-1,
                    ),
                )
                for node_info in job_resources["allocated_nodes"]
            ]
        # Fallback: use hostname from nodes.list
        if isinstance(nodes_data, str):
            return [(nodes_data, None)]
        hostname = nodes_data.get("list", "") if isinstance(nodes_data, dict) else ""
        return [(hostname, None)]

    def _describe_squeue(self, app_id: str) -> DescribeAppResponse | None:
        # NOTE: This method contains multiple compatibility checks for different SLURM versions
        # due to API format changes across versions (20.02, 23.02, 24.05, 24.11+).

        allocation_id, cluster_args = _slurm_target(app_id)
        if cluster_args:
            # Slurm otherwise prints CLUSTER: <name> before the JSON.
            cluster_args.append("--noheader")
        output = subprocess.check_output(
            ["squeue", "--json", *cluster_args, "-j", allocation_id],
            # The default filter may show only a successful component still
            # in its epilog, hiding a failed sibling that has already exited.
            env={**os.environ, "SQUEUE_STATES": "all"},
            stderr=PIPE,
            encoding="utf-8",
        )
        output_json = json.loads(output)
        jobs = output_json["jobs"]
        if not jobs:
            return None

        roles: dict[str, Role] = {}
        roles_statuses: dict[str, RoleStatus] = {}
        states: set[AppState] = set()

        for job in jobs:
            # job name is of the form "{role_name}-{replica_id}"
            role_name, _, replica_id = job["name"].rpartition("-")
            if not role_name or not replica_id.isdecimal():
                # Slurm allows renaming a component. Its group ID still
                # identifies the app, even when we cannot recover a replica.
                leader = _squeue_het_job_id(job)
                if leader and str(leader) == allocation_id:
                    states.add(get_appstate_from_job(job))
                continue

            entrypoint = job["command"]
            image = job["current_working_directory"]
            state = get_appstate_from_job(job)
            states.add(state)

            job_resources = job.get("job_resources")

            role = roles.setdefault(
                role_name,
                Role(
                    name=role_name,
                    image=image,
                    entrypoint=entrypoint,
                    num_replicas=0,
                ),
            )
            role_status = roles_statuses.setdefault(
                role_name,
                RoleStatus(role_name, replicas=[]),
            )

            # A job cancelled before allocation also has no job_resources.
            if state == AppState.PENDING or job_resources is None:
                role.num_replicas += 1
                role_status.replicas.append(
                    ReplicaStatus(
                        id=int(replica_id),
                        role=role_name,
                        state=state,
                        hostname=self._squeue_fallback_hostname(job, job_resources),
                    )
                )
            else:
                # NOTE: torchx schedules on slurm with sbatch + heterogenous job
                # where each replica is a "sub-job" so `allocated_nodes` will always be 1
                # but we deal with jobs that have not been launched with torchx
                # which can have multiple hosts per sub-job (count them as replicas)
                for hostname, resource in self._squeue_allocated_nodes(job_resources):
                    if resource is not None:
                        role.resource = resource
                    role.num_replicas += 1
                    role_status.replicas.append(
                        ReplicaStatus(
                            id=int(replica_id),
                            role=role_name,
                            state=state,
                            hostname=hostname,
                        )
                    )

        return DescribeAppResponse(
            app_id=app_id,
            roles=list(roles.values()),
            roles_statuses=list(roles_statuses.values()),
            state=_aggregate_job_state(states),
        )

    def log_iter(
        self,
        app_id: str,
        role_name: str,
        k: int = 0,
        regex: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        should_tail: bool = False,
        streams: Stream | None = None,
    ) -> Iterable[str]:
        if streams is None:
            log.info("log stream not specified, defaulting to STDERR")
        elif streams == Stream.COMBINED:
            raise ValueError(
                "SlurmScheduler does not support COMBINED log stream."
                " Use `stdout` or `stderr`"
            )

        extension = "out" if streams == Stream.STDOUT else "err"

        if since or until:
            log.warning(
                "since and/or until times specified for SlurmScheduler.log_iter."
                " These will be ignored and all log lines will be returned"
            )

        # srun expands SLURM_JOB_ID in the filename, but the job directory
        # and the status check in LogIterator use the complete handle.
        job_id, _ = _slurm_target(app_id)
        log_file = f"slurm-{job_id}-{role_name}-{k}.{extension}"
        job_dirs = _get_job_dirs()
        if app_id in job_dirs:
            log_file = os.path.join(job_dirs[app_id], log_file)

        iterator = LogIterator(app_id, log_file, self, should_tail=should_tail)
        # sometimes there's multiple lines per logged line
        iterator = split_lines_iterator(iterator)
        if regex:
            iterator = filter_regex(regex, iterator)
        return iterator

    def list(self, cfg: Mapping[str, CfgVal] | None = None) -> List[ListAppResponse]:
        try:
            return self._list_sacct()
        except subprocess.CalledProcessError:
            return self._list_squeue()

    def _list_sacct(self) -> List[ListAppResponse]:
        # By default sacct only returns accounting information of jobs launched on the current day
        # To return all jobs launched, set starttime to one second past unix epoch time
        # Starttime will be modified when listing jobs by timeframe is supported
        cmd = ["sacct", "--json", "-S1970-01-01-00:00:01"]
        # Unlike squeue, sacct needs the cluster selection on the command line.
        if clusters := os.environ.get("SLURM_CLUSTERS"):
            cmd.append(f"--clusters={clusters}")
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            check=True,
        )
        output_json = json.loads(p.stdout.decode("utf-8"))
        return _list_jobs(output_json["jobs"], accounting=True)

    def _list_squeue(self) -> List[ListAppResponse]:
        # if sacct isn't configured on the cluster, fallback to squeue which
        # only has currently running jobs
        p = subprocess.run(
            ["squeue", "--json", "--noheader"],
            stdout=subprocess.PIPE,
            check=True,
        )
        # With multiple clusters, squeue prints one JSON document per cluster.
        output = p.stdout.decode("utf-8")
        jobs = []
        decoder = json.JSONDecoder()
        pos = 0
        while pos < len(output):
            if output[pos].isspace():
                pos += 1
                continue
            document, pos = decoder.raw_decode(output, pos)
            jobs.extend(document["jobs"])
        return _list_jobs(jobs, accounting=False)


def create_scheduler(
    session_name: str,
    docker_client: "DockerClient | None" = None,
    **kwargs: Any,
) -> SlurmScheduler:
    return SlurmScheduler(
        session_name=session_name,
        docker_client=docker_client,
    )


def _save_job_dir(job_id: str, job_dir: str) -> None:
    with open(SLURM_JOB_DIRS, "at") as f:
        f.write(f"{job_id} = {job_dir}\n")


def _get_job_dirs() -> Mapping[str, str]:
    try:
        with open(SLURM_JOB_DIRS, "rt") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return {}

    out = {}
    for line in lines:
        first, _, second = line.partition("=")
        if not first or not second:
            continue
        out[first.strip()] = second.strip()
    return out
