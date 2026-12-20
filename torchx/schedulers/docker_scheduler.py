# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import fnmatch
import logging
import os.path
import re
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Iterable, Mapping

import yaml

import torchx
from torchx import settings
from torchx.schedulers.api import (
    DescribeAppResponse,
    ListAppResponse,
    Scheduler,
    Stream,
    StructuredOpts,
    filter_regex,
    split_lines,
)
from torchx.schedulers.devices import get_device_mounts
from torchx.schedulers.ids import make_unique
from torchx.specs.api import (
    UNKNOWN,
    AppDef,
    AppDryRunInfo,
    AppState,
    BindMount,
    CfgVal,
    DeviceMount,
    ReplicaStatus,
    Role,
    RoleStatus,
    VolumeMount,
    is_terminal,
    macros,
    runopts,
)
from torchx.workspace.docker_workspace import DockerWorkspaceMixin

if TYPE_CHECKING:
    from docker import DockerClient
    from docker.models.containers import Container

log: logging.Logger = logging.getLogger(__name__)

CONTAINER_STATE: dict[str, AppState] = {
    "created": AppState.SUBMITTED,
    "restarting": AppState.PENDING,
    "running": AppState.RUNNING,
    "paused": AppState.PENDING,
    "removing": AppState.PENDING,
    "dead": AppState.FAILED,
}


@dataclass
class DockerContainer:
    image: str
    command: list[str]
    kwargs: dict[str, object]


@dataclass
class DockerJob:
    app_id: str
    containers: list[DockerContainer]

    def __str__(self) -> str:
        return yaml.dump(self.containers)

    def __repr__(self) -> str:
        return str(self)


LABEL_VERSION: str = DockerWorkspaceMixin.LABEL_VERSION
LABEL_APP_ID: str = "torchx.pytorch.org/app-id"
LABEL_ROLE_NAME: str = "torchx.pytorch.org/role-name"
LABEL_REPLICA_ID: str = "torchx.pytorch.org/replica-id"
LABEL_LAUNCH_ID: str = "torchx.pytorch.org/launch-id"

NETWORK = "torchx"


def has_docker() -> bool:
    try:
        import docker
    except ImportError:
        return False

    try:
        docker.from_env()
        return True
    except docker.errors.DockerException:
        return False


def ensure_network(client: "DockerClient | None" = None) -> None:
    """
    This creates the torchx docker network. Multi-process safe.
    """
    import filelock
    from docker.errors import APIError

    if client is None:
        import docker

        client = docker.from_env()

    lock_path = os.path.join(tempfile.gettempdir(), "torchx_docker_network_lock")

    # Docker networks.create check_duplicate has a race condition so we need
    # to do client side locking to ensure only one network is created.
    with filelock.FileLock(lock_path, timeout=10):
        try:
            client.networks.create(name=NETWORK, driver="bridge", check_duplicate=True)
        except APIError as e:
            if "already exists" not in str(e):
                raise


@dataclass
class Opts(StructuredOpts):
    """Typed configuration options for DockerScheduler."""

    copy_env: list[str] | None = None
    """List of glob patterns of environment variables to copy if not set in AppDef. Ex: FOO_*"""

    env: dict[str, str] | None = None
    """Environment variables to be passed to the run. The separator sign can be either comma or semicolon (e.g. ENV1:v1,ENV2:v2,ENV3:v3 or ENV1:V1;ENV2:V2). Environment variables from env will be applied on top of the ones from copy_env."""

    privileged: bool = False
    """If true runs the container with elevated permissions. Equivalent to running with `docker run --privileged`."""


def _remove_failed_launch(container: "Container") -> None:
    try:
        container.remove(force=True)
    except Exception:
        # Continue rolling back other replicas and preserve the launch error.
        log.warning("failed to remove container `%s`", container.id, exc_info=True)


def _create_replica(client: "DockerClient", container: DockerContainer) -> "Container":
    from docker.errors import ImageNotFound, NotFound

    kwargs = container.kwargs.copy()
    name = kwargs.get("name")
    labels = kwargs.get("labels", {})
    launch_id = uuid.uuid4().hex
    if isinstance(labels, dict):
        # The same dryrun can be submitted more than once.
        kwargs["labels"] = {**labels, LABEL_LAUNCH_ID: launch_id}

    try:
        return client.containers.create(
            container.image, container.command, detach=True, **kwargs
        )
    except ImageNotFound:
        raise  # The caller will pull the image and retry.
    except BaseException:
        # docker-py also inspects the new container before returning its handle.
        # Either HTTP response can be lost after Docker has reserved the name.
        if isinstance(name, str) and isinstance(labels, dict):
            try:
                replica = client.containers.get(name)
                if replica.labels.get(LABEL_LAUNCH_ID) == launch_id:
                    _remove_failed_launch(replica)
            except NotFound:
                pass
            except Exception:
                log.warning("failed to inspect container `%s`", name, exc_info=True)
        raise


class DockerScheduler(DockerWorkspaceMixin, Scheduler[Opts]):
    """
    DockerScheduler is a TorchX scheduling interface to Docker.

    This is exposed via the scheduler `local_docker`.

    This scheduler runs the provided app via the local docker runtime using the
    specified images in the AppDef. Docker must be installed and running.  This
    provides the closest environment to schedulers that natively use Docker such
    as Kubernetes.

    .. note:: docker doesn't provide gang scheduling mechanisms. If one replica
              in a job fails, only that replica will be restarted.


    **Config Options**

    .. runopts::
        class: torchx.schedulers.docker_scheduler.create_scheduler

    **Mounts**

    This class supports bind mounting directories and named volumes.

    * bind mount: ``type=bind,src=<host path>,dst=<container path>[,readonly]``
    * named volume: ``type=volume,src=<name>,dst=<container path>[,readonly]``
    * devices: ``type=device,src=<name>[,dst=<container path>][,permissions=rwm]``

    See :py:func:`torchx.specs.parse_mounts` for more info.

    .. compatibility::
        type: scheduler
        features:
            cancel: true
            logs: true
            distributed: true
            describe: |
                Partial support. DockerScheduler will return job and replica
                status but does not provide the complete original AppSpec.
            workspaces: true
            mounts: true
            elasticity: false
    """

    def __init__(self, session_name: str) -> None:
        # NOTE: make sure any new init options are supported in create_scheduler(...)
        super().__init__("docker", session_name)

    def schedule(self, dryrun_info: AppDryRunInfo[DockerJob, Opts]) -> str:
        from docker.errors import ImageNotFound

        client = self._docker_client

        req = dryrun_info.request

        images = set()
        for container in req.containers:
            images.add(container.image)
        for image in images:
            if image.startswith("sha256:"):
                continue
            log.info("pulling container image: `%s` (this may take a while)", image)
            try:
                client.images.pull(image)
            except Exception as e:
                log.warning(
                    "failed to pull image `%s`, falling back to local: %s", image, e
                )

        ensure_network(self._docker_client)

        with ExitStack() as rollback:
            for container in req.containers:
                # run(detach=True) returns the handle only after start succeeds.
                # Register cleanup as soon as we own the container instead.
                try:
                    replica = _create_replica(client, container)
                except ImageNotFound:
                    # Preserve docker-py's pull-and-retry behavior.
                    client.images.pull(
                        container.image, platform=container.kwargs.get("platform")
                    )
                    replica = _create_replica(client, container)
                rollback.callback(_remove_failed_launch, replica)
                replica.start()
            rollback.pop_all()

        return req.app_id

    def _submit_dryrun(self, app: AppDef, cfg: Opts) -> AppDryRunInfo[DockerJob, Opts]:
        from docker.types import DeviceRequest, Mount

        default_env = {}
        if cfg.copy_env:
            keys = set()
            for pattern in cfg.copy_env:
                keys |= set(fnmatch.filter(os.environ.keys(), pattern))
            for k in keys:
                default_env[k] = os.environ[k]

        if cfg.env:
            default_env.update(cfg.env)

        app_id = make_unique(app.name)
        req = DockerJob(app_id=app_id, containers=[])
        # trim app_id and role name in case name is longer than 64 letters
        rank0_name = f"{app_id[-30:]}-{app.roles[0].name[:30]}-0"
        for role in app.roles:
            mounts = []
            devices = []
            # iterate over a local concatenation; appending to `role.mounts`
            # would mutate the caller's AppDef and duplicate the DeviceMounts
            # on the next dryrun/schedule of the same app
            for mount in [*role.mounts, *get_device_mounts(role.resource.devices)]:
                if isinstance(mount, BindMount):
                    mounts.append(
                        Mount(
                            target=mount.dst_path,
                            source=mount.src_path,
                            read_only=mount.read_only,
                            type="bind",
                        )
                    )
                elif isinstance(mount, VolumeMount):
                    mounts.append(
                        Mount(
                            target=mount.dst_path,
                            source=mount.src,
                            read_only=mount.read_only,
                            type="volume",
                        )
                    )
                elif isinstance(mount, DeviceMount):
                    devices.append(
                        f"{mount.src_path}:{mount.dst_path}:{mount.permissions}"
                    )
                else:
                    raise TypeError(f"unknown mount type {mount}")

            for replica_id in range(role.num_replicas):
                values = macros.Values(
                    img_root="",
                    app_id=app_id,
                    replica_id=str(replica_id),
                    rank0_env="TORCHX_RANK0_HOST",
                )
                replica_role = values.apply(role)
                # trim app_id and role name in case name is longer than 64 letters. Assume replica_id is less than 10_000. Remove invalid prefixes (https://github.com/moby/moby/blob/master/daemon/names/names.go#L6).
                name = re.sub(
                    r"^[^a-zA-Z0-9]+",
                    "",
                    f"{app_id[-30:]}-{role.name[:30]}-{replica_id}",
                )
                env = default_env.copy()
                if replica_role.env:
                    env.update(replica_role.env)

                # configure distributed host envs
                env["TORCHX_RANK0_HOST"] = rank0_name
                env[settings.ENV_TORCHX_IMAGE] = replica_role.image

                c = DockerContainer(
                    image=replica_role.image,
                    command=[replica_role.entrypoint] + replica_role.args,
                    kwargs={
                        "name": name,
                        "environment": env,
                        "labels": {
                            LABEL_VERSION: torchx.__version__,
                            LABEL_APP_ID: app_id,
                            LABEL_ROLE_NAME: role.name,
                            LABEL_REPLICA_ID: str(replica_id),
                        },
                        "hostname": name,
                        "privileged": cfg.privileged or False,
                        "network": NETWORK,
                        "mounts": mounts,
                        "devices": devices,
                    },
                )
                if replica_role.max_retries > 0:
                    c.kwargs["restart_policy"] = {
                        "Name": "on-failure",
                        "MaximumRetryCount": replica_role.max_retries,
                    }
                resource = replica_role.resource
                if resource.memMB >= 0:
                    # To support PyTorch dataloaders we need to set /dev/shm to
                    # larger than the 64M default.
                    c.kwargs["mem_limit"] = c.kwargs["shm_size"] = (
                        f"{int(resource.memMB)}m"
                    )
                if resource.cpu >= 0:
                    c.kwargs["nano_cpus"] = int(resource.cpu * 1e9)
                if resource.gpu > 0:
                    # `compute` means a CUDA or OpenCL capable device.
                    # For more info:
                    # * https://github.com/docker/docker-py/blob/master/docker/types/containers.py
                    # * https://github.com/NVIDIA/nvidia-container-runtime
                    c.kwargs["device_requests"] = [
                        DeviceRequest(
                            count=resource.gpu,
                            capabilities=[["compute", "utility"]],
                        )
                    ]
                req.containers.append(c)

        return AppDryRunInfo(req, repr)

    def _validate(self, app: AppDef, scheduler: str, cfg: Opts) -> None:
        # Skip validation step
        pass

    def _get_container(self, app_id: str, role: str, replica_id: int) -> "Container":
        client = self._docker_client
        containers = client.containers.list(
            all=True,
            filters={
                "label": [
                    f"{LABEL_APP_ID}={app_id}",
                    f"{LABEL_ROLE_NAME}={role}",
                    f"{LABEL_REPLICA_ID}={replica_id}",
                ]
            },
        )
        if len(containers) == 0:
            raise RuntimeError(
                f"failed to find container for {app_id}/{role}/{replica_id}"
            )
        elif len(containers) > 1:
            raise RuntimeError(
                f"found multiple containers for {app_id}/{role}/{replica_id}: {containers}"
            )
        return containers[0]

    def _get_containers(self, app_id: str) -> list["Container"]:
        client = self._docker_client
        return client.containers.list(
            all=True, filters={"label": f"{LABEL_APP_ID}={app_id}"}
        )

    def _cancel_existing(self, app_id: str) -> None:
        containers = self._get_containers(app_id)
        for container in containers:
            container.stop()

    def _run_opts(self) -> runopts:
        return Opts.as_runopts()

    def _get_app_state(self, container: "Container") -> AppState:
        if container.status == "exited":
            # docker doesn't have success/failed states -- we have to call
            # `wait()` to get the exit code to determine that
            status = container.wait(timeout=10)
            if status["StatusCode"] == 0:
                state = AppState.SUCCEEDED
            else:
                state = AppState.FAILED
        else:
            state = CONTAINER_STATE[container.status]
        return state

    def describe(self, app_id: str) -> DescribeAppResponse | None:
        roles = {}
        roles_statuses = {}

        states = []

        containers = self._get_containers(app_id)
        if not containers:
            # either the app never existed or docker already GC'ed the
            # containers; per the Scheduler contract return None
            return None
        for container in containers:
            role = container.labels[LABEL_ROLE_NAME]
            replica_id = container.labels[LABEL_REPLICA_ID]

            if role not in roles:
                # docker-py returns None once the image record is deleted
                image = container.image
                if image is None:
                    image_name = UNKNOWN
                else:
                    image_name = image.tags[0] if image.tags else image.id
                roles[role] = Role(
                    name=role,
                    num_replicas=0,
                    image=image_name,
                )
                roles_statuses[role] = RoleStatus(role, [])
            roles[role].num_replicas += 1

            state = self._get_app_state(container)

            roles_statuses[role].replicas.append(
                ReplicaStatus(
                    id=int(replica_id),
                    role=role,
                    state=state,
                    hostname=container.name,
                )
            )
            states.append(state)

        if all(is_terminal(state) for state in states):
            if all(state == AppState.SUCCEEDED for state in states):
                state = AppState.SUCCEEDED
            else:
                state = AppState.FAILED
        else:
            state = next(state for state in states if not is_terminal(state))

        return DescribeAppResponse(
            app_id=app_id,
            roles=list(roles.values()),
            roles_statuses=list(roles_statuses.values()),
            state=state,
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
        c = self._get_container(app_id, role_name, k)

        logs = c.logs(
            since=since,
            until=until,
            stream=should_tail,
            stderr=streams != Stream.STDOUT,
            stdout=streams != Stream.STDERR,
        )

        if isinstance(logs, (bytes, str)):
            logs = _to_str(logs)

            if len(logs) == 0:
                logs = []
            else:
                logs = split_lines(logs)

        logs = map(_to_str, logs)

        if regex:
            return filter_regex(regex, logs)
        else:
            return logs

    def list(self, cfg: Mapping[str, CfgVal] | None = None) -> list[ListAppResponse]:
        unique_apps = {
            ListAppResponse(
                app_id=cntr.labels[LABEL_APP_ID], state=self._get_app_state(cntr)
            )
            for cntr in self._docker_client.containers.list(
                all=True, filters={"label": LABEL_APP_ID}
            )
        }
        return list(unique_apps)


def _to_str(a: str | bytes) -> str:
    if isinstance(a, bytes):
        a = a.decode("utf-8")
    return a


def create_scheduler(session_name: str, **kwargs: Any) -> DockerScheduler:
    return DockerScheduler(
        session_name=session_name,
    )
