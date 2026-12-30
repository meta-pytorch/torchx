#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import datetime
import os
from contextlib import contextmanager
from typing import Generator, Mapping, cast
from unittest.mock import MagicMock, patch

from torchx.runner import Runner, get_runner
from torchx.schedulers import SchedulerFactory
from torchx.schedulers.api import DescribeAppResponse, ListAppResponse, Scheduler
from torchx.schedulers.local_scheduler import (
    LocalDirectoryImageProvider,
    create_scheduler,
)
from torchx.settings import ENV_TORCHX_JOB_ID, ENV_TORCHX_PARENT_RUN_ID
from torchx.specs import (
    AppDef,
    AppDryRunInfo,
    AppHandle,
    AppState,
    CfgVal,
    Resource,
    Role,
    UnknownAppException,
    UnknownSchedulerException,
    Workspace,
    parse_app_handle,
    runopts,
)
from torchx.specs.finder import ComponentNotFoundException
from torchx.testing.fixtures import TestWithTmpDir
from torchx.util.types import none_throws
from torchx.workspace import WorkspaceMixin, pin_workspace_images

GET_SCHEDULER_FACTORIES = "torchx.runner.api.get_scheduler_factories"


class resource:
    SMALL = Resource(cpu=1, gpu=0, memMB=1024)
    MEDIUM = Resource(cpu=4, gpu=0, memMB=(4 * 1024))
    LARGE = Resource(cpu=16, gpu=0, memMB=(16 * 1024))


SESSION_NAME = "test_session"


def get_full_path(name: str) -> str:
    return os.path.join(os.path.dirname(__file__), "resource", name)


class _NoopScheduler(Scheduler[Mapping[str, CfgVal]]):
    """Concrete `Scheduler` that schedules nothing; no workspace support."""

    def schedule(self, dryrun_info: AppDryRunInfo) -> str:
        return "app-id"

    def _submit_dryrun(
        self, app: AppDef, cfg: Mapping[str, CfgVal]
    ) -> AppDryRunInfo[AppDef]:
        return AppDryRunInfo(app, str)

    def describe(self, app_id: str) -> DescribeAppResponse | None:
        return None

    def list(self, cfg: Mapping[str, CfgVal] | None = None) -> list[ListAppResponse]:
        return []

    def _cancel_existing(self, app_id: str) -> None:
        pass


class _BuildRecordingScheduler(WorkspaceMixin[None], _NoopScheduler):
    """Appends each workspace it actually builds to *builds* -- cache hits are not recorded.

    Caches on ``(image, workspace)``, as the real builders do.
    """

    def __init__(self, builds: list[str]) -> None:
        super().__init__(backend="ignored", session_name="ignored")
        self.builds = builds
        self.built_roles: list[Role] = []

    def caching_build_workspace_and_update_role(
        self,
        role: Role,
        cfg: Mapping[str, CfgVal],
        build_cache: dict[object, object],
    ) -> None:
        self.built_roles.append(role)
        workspace = str(role.workspace)
        key = (role.image, workspace)
        if key not in build_cache:
            self.builds.append(workspace)
            build_cache[key] = f"built-{len(self.builds)}"
        role.image = str(build_cache[key])


class _EnvWritingScheduler(_BuildRecordingScheduler):
    def caching_build_workspace_and_update_role(
        self,
        role: Role,
        cfg: Mapping[str, CfgVal],
        build_cache: dict[object, object],
    ) -> None:
        workspace = str(role.workspace)
        super().caching_build_workspace_and_update_role(role, cfg, build_cache)
        role.env["WORKSPACE_DIR"] = workspace


@dataclasses.dataclass
class _RoleWithExtraField(Role):
    extra: str = ""


class _ExtraFieldWritingScheduler(_BuildRecordingScheduler):
    def caching_build_workspace_and_update_role(
        self,
        role: Role,
        cfg: Mapping[str, CfgVal],
        build_cache: dict[object, object],
    ) -> None:
        super().caching_build_workspace_and_update_role(role, cfg, build_cache)
        assert isinstance(role, _RoleWithExtraField), (
            f"this scheduler only builds `_RoleWithExtraField`, got `{type(role)}`"
        )
        role.extra = "written-by-the-build"


class _EnvWritingForOneRoleScheduler(_BuildRecordingScheduler):
    def caching_build_workspace_and_update_role(
        self,
        role: Role,
        cfg: Mapping[str, CfgVal],
        build_cache: dict[object, object],
    ) -> None:
        workspace = str(role.workspace)
        super().caching_build_workspace_and_update_role(role, cfg, build_cache)
        if role.name == "b":
            role.env["WORKSPACE_DIR"] = workspace


@patch("torchx.runner.events.record")
class RunnerTest(TestWithTmpDir):
    def setUp(self) -> None:
        super().setUp()
        self.write_shell_script("touch.sh", ["touch $1"])
        self.write_shell_script("fail.sh", ["exit 1"])
        self.write_shell_script("sleep.sh", ["sleep $1"])

        self.cfg: dict[str, CfgVal] = {}

    @contextmanager
    def get_runner(self) -> Generator[Runner, None, None]:
        with Runner(
            SESSION_NAME,
            scheduler_factories={"local_dir": cast(SchedulerFactory, create_scheduler)},
            scheduler_params={
                "image_provider_class": LocalDirectoryImageProvider,
            },
        ) as runner:
            yield runner

    def test_unknown_scheduler(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                name="sleep",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="sleep.sh",
                args=["1"],
            )
            app = AppDef("name", roles=[role])
            with self.assertRaises(UnknownSchedulerException):
                runner.run(app, scheduler="does_not_exist", cfg=self.cfg)

    def test_validate_no_roles(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            app = AppDef("no roles")
            with self.assertRaises(ValueError):
                runner.run(app, scheduler="local_dir")

    def test_validate_no_resource(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                "no resource",
                image="no_image",
                entrypoint="echo",
                args=["hello_world"],
            )
            app = AppDef("no resource", roles=[role])
            with self.assertRaises(ValueError):
                runner.run(app, scheduler="local_dir")

    def test_validate_invalid_replicas(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                "invalid replicas",
                image="torch",
                entrypoint="echo",
                args=["hello_world"],
                num_replicas=0,
                resource=Resource(cpu=1, gpu=0, memMB=500),
            )
            app = AppDef("invalid replicas", roles=[role])
            with self.assertRaises(ValueError):
                runner.run(app, scheduler="local_dir")

    def test_session_id(self, record_mock: MagicMock) -> None:
        test_file = self.tmpdir / "test_file"

        with self.get_runner() as runner:
            self.assertEqual(1, len(runner.scheduler_backends()))
            role = Role(
                name="touch",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="touch.sh",
                args=[str(test_file)],
            )
            app = AppDef("name", roles=[role])

            app_handle_1 = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            none_throws(runner.wait(app_handle_1, wait_interval=0.1))

            app_handle_2 = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            none_throws(runner.wait(app_handle_2, wait_interval=0.1))

            from torchx.util.session import CURRENT_SESSION_ID

            self.assertIsNotNone(CURRENT_SESSION_ID)
            record_mock.assert_called()
            for i in range(record_mock.call_count):
                event = record_mock.call_args_list[i].args[0]
                self.assertEqual(event.session, CURRENT_SESSION_ID)

    def test_empty_session_id(self, _: MagicMock) -> None:
        empty_session_name = ""
        with Runner(
            empty_session_name,
            {"local": cast(SchedulerFactory, create_scheduler)},
        ) as runner:
            app = AppDef(
                "__unused_for_test__",
                roles=[
                    Role(
                        name="echo",
                        image=str(self.tmpdir),
                        resource=resource.SMALL,
                        entrypoint="echo",
                        args=["__unused_for_test__"],
                    )
                ],
            )

            app_handle = runner.run(app, "local", self.cfg)
            runner.wait(app_handle, wait_interval=0.1)

            scheduler, session_name, app_id = parse_app_handle(app_handle)
            self.assertEqual(scheduler, "local")
            self.assertEqual(empty_session_name, session_name)
            self.assertEqual(app_handle, f"local:///{app_id}")

    def test_run(self, record_mock: MagicMock) -> None:
        test_file = self.tmpdir / "test_file"

        with self.get_runner() as runner:
            self.assertEqual(1, len(runner.scheduler_backends()))
            role = Role(
                name="touch",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="touch.sh",
                args=[str(test_file)],
            )
            app = AppDef("name", roles=[role])

            app_handle = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            app_status = none_throws(runner.wait(app_handle, wait_interval=0.1))
            self.assertEqual(AppState.SUCCEEDED, app_status.state)
            from torchx.util.session import CURRENT_SESSION_ID

            self.assertIsNotNone(CURRENT_SESSION_ID)
            record_mock.assert_called()
            for i in range(record_mock.call_count):
                event = record_mock.call_args_list[i].args[0]
                self.assertEqual(event.session, CURRENT_SESSION_ID)

    def test_run_dryrun_true(self, record_mock: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                name="echo",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello"],
            )
            app = AppDef("name", roles=[role])

            result = runner.run(app, scheduler="local_dir", cfg=self.cfg, dryrun=True)
            self.assertIsInstance(
                result, AppDryRunInfo, "run(dryrun=True) returns AppDryRunInfo"
            )

    def test_run_dryrun_false(self, record_mock: MagicMock) -> None:
        test_file = self.tmpdir / "test_run_dryrun_false"

        with self.get_runner() as runner:
            role = Role(
                name="touch",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="touch.sh",
                args=[str(test_file)],
            )
            app = AppDef("name", roles=[role])

            result = runner.run(app, scheduler="local_dir", cfg=self.cfg, dryrun=False)
            self.assertIsInstance(
                result, str, "run(dryrun=False) returns AppHandle (str)"
            )

    def test_dryrun(self, record_mock: MagicMock) -> None:
        scheduler_mock = MagicMock()
        scheduler_mock.run_opts.return_value.resolve.return_value = {
            **self.cfg,
            "foo": "bar",
        }
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role = Role(
                name="touch",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role])
            runner.dryrun(app, "local_dir", cfg=self.cfg)
            scheduler_mock.submit_dryrun.assert_called_once()
            submitted_app, resolved_cfg = scheduler_mock.submit_dryrun.call_args[0]
            self.assertEqual(app.name, submitted_app.name)
            self.assertEqual({**self.cfg, "foo": "bar"}, resolved_cfg)
            scheduler_mock._validate.assert_called_once()
            from torchx.util.session import CURRENT_SESSION_ID

            self.assertIsNotNone(CURRENT_SESSION_ID)
            record_mock.assert_called()
            for i in range(record_mock.call_count):
                event = record_mock.call_args_list[i].args[0]
                self.assertEqual(event.session, CURRENT_SESSION_ID)

    def test_dryrun_env_variables(self, _: MagicMock) -> None:
        scheduler_mock = MagicMock()
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role1 = Role(
                name="echo1",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            role2 = Role(
                name="echo2",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role1, role2])
            runner.dryrun(app, "local_dir", cfg=self.cfg)
            submitted_app = scheduler_mock.submit_dryrun.call_args[0][0]
            for role in submitted_app.roles:
                self.assertEqual(
                    role.env[ENV_TORCHX_JOB_ID],
                    "local_dir://" + SESSION_NAME + "/${app_id}",
                )
            for role in app.roles:
                self.assertNotIn(
                    ENV_TORCHX_JOB_ID, role.env, "caller's AppDef must not be mutated"
                )

    def test_dryrun_trackers_parent_run_id_as_paramenter(self, _: MagicMock) -> None:
        scheduler_mock = MagicMock()
        expected_parent_run_id = "123"
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role1 = Role(
                name="echo1",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            role2 = Role(
                name="echo2",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role1, role2])
            runner.dryrun(
                app, "local_dir", cfg=self.cfg, parent_run_id=expected_parent_run_id
            )
            submitted_app = scheduler_mock.submit_dryrun.call_args[0][0]
            for role in submitted_app.roles:
                self.assertEqual(
                    role.env[ENV_TORCHX_PARENT_RUN_ID],
                    expected_parent_run_id,
                )

    @patch("torchx.runner.api.get_configured_trackers")
    def test_dryrun_setup_trackers(
        self, config_trackers_mock: MagicMock, _: MagicMock
    ) -> None:
        config_trackers_mock.return_value = {
            "my_tracker1": "s3://config1.txt",
            "my_tracker2": "s3://config2.txt",
        }
        scheduler_mock = MagicMock()
        expected_trackers = "my_tracker1,my_tracker2"
        expected_tracker1_config = "s3://config1.txt"
        expected_tracker2_config = "s3://config2.txt"

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role1 = Role(
                name="echo1",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            role2 = Role(
                name="echo2",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role1, role2])
            runner.dryrun(app, "local_dir", cfg=self.cfg, parent_run_id="999")
            submitted_app = scheduler_mock.submit_dryrun.call_args[0][0]
            for role in submitted_app.roles:
                self.assertEqual(
                    role.env["TORCHX_TRACKERS"],
                    expected_trackers,
                )
                self.assertEqual(
                    role.env["TORCHX_TRACKER_MY_TRACKER1_CONFIG"],
                    expected_tracker1_config,
                )
                self.assertEqual(
                    role.env["TORCHX_TRACKER_MY_TRACKER2_CONFIG"],
                    expected_tracker2_config,
                )

    @patch.dict(
        os.environ,
        {
            "TORCHX_TRACKERS": "my_tracker1,my_tracker2",
            "TORCHX_TRACKER_MY_TRACKER1_CONFIG": "s3://config1.txt",
            "TORCHX_TRACKER_MY_TRACKER2_CONFIG": "s3://config2.txt",
        },
    )
    def test_dryrun_setup_trackers_as_env_variable(self, _: MagicMock) -> None:
        scheduler_mock = MagicMock()
        expected_trackers = "my_tracker1,my_tracker2"
        expected_tracker1_config = "s3://config1.txt"
        expected_tracker2_config = "s3://config2.txt"

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role1 = Role(
                name="echo1",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            role2 = Role(
                name="echo2",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role1, role2])
            runner.dryrun(app, "local_dir", cfg=self.cfg, parent_run_id="999")
            submitted_app = scheduler_mock.submit_dryrun.call_args[0][0]
            for role in submitted_app.roles:
                self.assertEqual(
                    role.env["TORCHX_TRACKERS"],
                    expected_trackers,
                )
                self.assertEqual(
                    role.env["TORCHX_TRACKER_MY_TRACKER1_CONFIG"],
                    expected_tracker1_config,
                )
                self.assertEqual(
                    role.env["TORCHX_TRACKER_MY_TRACKER2_CONFIG"],
                    expected_tracker2_config,
                )

    def test_dryrun_does_not_mutate_caller_appdef(self, _: MagicMock) -> None:
        sched1_mock = MagicMock()
        sched2_mock = MagicMock()
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "sched1": lambda session_name, **kwargs: sched1_mock,
                "sched2": lambda session_name, **kwargs: sched2_mock,
            },
        ) as runner:
            role = Role(
                name="echo",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
            )
            app = AppDef("name", roles=[role])
            pristine_app = copy.deepcopy(app)

            runner.dryrun(app, "sched1", cfg=self.cfg)
            runner.dryrun(app, "sched2", cfg=self.cfg)

            self.assertEqual(
                pristine_app, app, "dryrun must not mutate the caller's AppDef"
            )
            # each dryrun's env injection lands on the submitted copy
            for scheduler, scheduler_mock in [
                ("sched1", sched1_mock),
                ("sched2", sched2_mock),
            ]:
                submitted_app = scheduler_mock.submit_dryrun.call_args[0][0]
                self.assertEqual(
                    f"{scheduler}://{SESSION_NAME}/${{app_id}}",
                    submitted_app.roles[0].env[ENV_TORCHX_JOB_ID],
                )

    def test_dryrun_with_non_deepcopyable_overrides(self, _: MagicMock) -> None:
        """Role.overrides may hold values deepcopy chokes on (e.g. an APF
        fbpkg Future attached before dryrun); dryrun must succeed and the
        submitted copy must SHARE the overrides dict with the caller's role
        so a resolution through either side benefits both."""
        sched_mock = MagicMock()
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "sched": lambda session_name, **kwargs: sched_mock,
            },
        ) as runner:
            future: concurrent.futures.Future[str] = concurrent.futures.Future()
            role = Role(
                name="echo",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="echo",
                args=["hello world"],
                overrides={"image": future, "entrypoint": lambda: "echo"},
            )
            app = AppDef("name", roles=[role])

            runner.dryrun(app, "sched", cfg=self.cfg)

            submitted_role = sched_mock.submit_dryrun.call_args[0][0].roles[0]
            self.assertIs(
                role.overrides,
                submitted_role.overrides,
                "the copy must share the caller's overrides dict",
            )
            self.assertIsNot(
                role, submitted_role, "dryrun must still operate on a role copy"
            )

    def test_dryrun_with_workspace(self, _: MagicMock) -> None:
        class TestScheduler(WorkspaceMixin[None], Scheduler):
            def __init__(self, build_new_img: bool) -> None:
                super().__init__(backend="ignored", session_name="ignored")
                self.build_new_img = build_new_img

            # pyrefly: ignore [bad-return]
            def schedule(self, dryrun_info: AppDryRunInfo) -> str:
                pass

            def _submit_dryrun(
                self, app: AppDef, cfg: Mapping[str, CfgVal]
            ) -> AppDryRunInfo[AppDef]:
                # pyrefly: ignore [bad-argument-type]
                return AppDryRunInfo(app, lambda s: s)

            def describe(self, app_id: str) -> DescribeAppResponse | None:
                pass

            # pyrefly: ignore [bad-override]
            def list(
                self,
                cfg: Mapping[str, CfgVal] | None = None,
                # pyrefly: ignore [bad-return]
            ) -> list[DescribeAppResponse]:
                pass

            def _cancel_existing(self, app_id: str) -> None:
                pass

            def build_workspace_and_update_role(
                self,
                role: Role,
                workspace: str,
                cfg: Mapping[str, CfgVal],
            ) -> None:
                if self.build_new_img:
                    role.image = f"{role.image}_new"
                    role.env["SRC_WORKSPACE"] = workspace

        def create_role(image: str, workspace: str | None = None) -> Role:
            return Role(
                name="noop",
                image=image,
                resource=resource.SMALL,
                entrypoint="/bin/true",
                workspace=Workspace.from_str(workspace),
            )

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "no-build-img": lambda session_name, **kwargs: TestScheduler(
                    build_new_img=False
                ),
                "builds-img": lambda session_name, **kwargs: TestScheduler(
                    build_new_img=True
                ),
            },
        ) as runner:
            app = AppDef(
                "ignored",
                roles=[create_role(image="foo"), create_role(image="bar")],
            )
            roles = runner.dryrun(
                app, "no-build-img", workspace="//workspace"
            ).request.roles
            self.assertEqual("foo", roles[0].image)
            self.assertEqual("bar", roles[1].image)

            roles = runner.dryrun(
                app, "builds-img", workspace="//workspace"
            ).request.roles

            # workspace is attached to role[0] when role[0].workspace is `None`
            self.assertEqual("foo_new", roles[0].image)
            self.assertEqual("bar", roles[1].image)

            # now run with role[0] having workspace attribute defined
            app = AppDef(
                "ignored",
                roles=[
                    create_role(image="foo", workspace="//should_be_overriden"),
                    create_role(image="bar"),
                ],
            )
            roles = runner.dryrun(
                app, "builds-img", workspace="//workspace"
            ).request.roles
            # workspace argument should override role[0].workspace attribute
            self.assertEqual("foo_new", roles[0].image)
            self.assertEqual("//workspace", roles[0].env["SRC_WORKSPACE"])
            self.assertEqual("bar", roles[1].image)

            # now run with both role[0] and role[1] having workspace attr
            app = AppDef(
                "ignored",
                roles=[
                    create_role(image="foo", workspace="//foo"),
                    create_role(image="bar", workspace="//bar"),
                ],
            )
            roles = runner.dryrun(
                app, "builds-img", workspace="//workspace"
            ).request.roles

            # workspace argument should override role[0].workspace attribute
            self.assertEqual("foo_new", roles[0].image)
            self.assertEqual("//workspace", roles[0].env["SRC_WORKSPACE"])
            self.assertEqual("bar_new", roles[1].image)
            self.assertEqual("//bar", roles[1].env["SRC_WORKSPACE"])

            # now run with both role[0] and role[1] having workspace attr but no workspace arg
            app = AppDef(
                "ignored",
                roles=[
                    create_role(image="foo", workspace="//foo"),
                    create_role(image="bar", workspace="//bar"),
                ],
            )
            roles = runner.dryrun(app, "builds-img", workspace=None).request.roles
            self.assertEqual("foo_new", roles[0].image)
            self.assertEqual("//foo", roles[0].env["SRC_WORKSPACE"])
            self.assertEqual("bar_new", roles[1].image)
            self.assertEqual("//bar", roles[1].env["SRC_WORKSPACE"])

    def test_dryrun_logs_workspace_override_of_role0(self, _: MagicMock) -> None:
        # role[0] is not the last role, so the log must not name the last role
        # and must show the workspace that replaces role[0]'s own
        builds: list[str] = []
        app = AppDef(
            "ignored",
            roles=[self._role("trainer", "foo", "//role"), self._role("ps", "bar")],
        )
        with self._workspace_runner(builds) as runner:
            with self.assertLogs("torchx.runner.api", level="INFO") as logs:
                runner.dryrun(app, "builds-img", workspace="//arg")

        self.assertEqual(["//arg"], builds)
        (msg,) = [
            r.getMessage()
            for r in logs.records
            if "overriding" in r.getMessage().lower()
        ]
        self.assertIn("role[0] (`trainer`) workspace `//role` with `//arg`", msg)

    @staticmethod
    def _workspace_runner(builds: list[str]) -> Runner:
        return Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "builds-img": lambda session_name, **kwargs: _BuildRecordingScheduler(
                    builds
                ),
                "writes-env": lambda session_name, **kwargs: _EnvWritingScheduler(
                    builds
                ),
                "writes-env-for-b": lambda session_name,
                **kwargs: _EnvWritingForOneRoleScheduler(builds),
                "writes-extra": lambda session_name,
                **kwargs: _ExtraFieldWritingScheduler(builds),
                "no-workspace": lambda session_name, **kwargs: _NoopScheduler(
                    backend="ignored", session_name="ignored"
                ),
            },
        )

    @staticmethod
    def _role(name: str, image: str, workspace: str | None = None) -> Role:
        return Role(
            name=name,
            image=image,
            resource=resource.SMALL,
            entrypoint="/bin/true",
            workspace=Workspace.from_str(workspace) if workspace else None,
        )

    def test_build_workspace_builds_shared_workspace_once(self, _: MagicMock) -> None:
        builds: list[str] = []
        app = AppDef(
            "ignored",
            roles=[
                self._role("a", "foo", "//shared"),
                self._role("b", "foo", "//shared"),
                self._role("c", "bar", "//other"),
                self._role("d", "prebuilt"),
            ],
        )
        with self._workspace_runner(builds) as runner:
            images = runner.build_workspace(app, "builds-img")

        self.assertEqual(["//shared", "//other"], builds)
        self.assertEqual(
            {
                ("foo", Workspace.from_str("//shared")): "built-1",
                ("bar", Workspace.from_str("//other")): "built-2",
            },
            images,
        )

    def test_build_workspace_keys_one_workspace_by_each_base_image(
        self, _: MagicMock
    ) -> None:
        builds: list[str] = []
        app = AppDef(
            "ignored",
            roles=[
                self._role("a", "foo", "//shared"),
                self._role("b", "bar", "//shared"),
            ],
        )
        with self._workspace_runner(builds) as runner:
            images = runner.build_workspace(app, "builds-img")

        self.assertEqual(["//shared", "//shared"], builds)
        self.assertEqual(
            {
                ("foo", Workspace.from_str("//shared")): "built-1",
                ("bar", Workspace.from_str("//shared")): "built-2",
            },
            images,
        )

    def test_build_workspace_pins_each_base_image_to_its_own_build(
        self, _: MagicMock
    ) -> None:
        with self._workspace_runner([]) as runner:
            images = runner.build_workspace(
                AppDef(
                    "ignored",
                    roles=[
                        self._role("a", "foo", "//shared"),
                        self._role("b", "bar", "//shared"),
                    ],
                ),
                "builds-img",
            )
            other = AppDef(
                "other",
                roles=[
                    self._role("c", "bar", "//shared"),
                    self._role("d", "foo", "//shared"),
                ],
            )
            pin_workspace_images(other, images)

        self.assertEqual(["built-2", "built-1"], [r.image for r in other.roles])

    def test_build_workspace_omits_a_build_that_wrote_beyond_the_image(
        self, _: MagicMock
    ) -> None:
        app = AppDef("ignored", roles=[self._role("a", "foo", "//ws")])
        with self._workspace_runner([]) as runner:
            with self.assertLogs("torchx.runner.api", level="WARNING") as logs:
                images = runner.build_workspace(app, "writes-env")
            self.assertEqual({}, images)
            self.assertIsNone(
                runner.build_workspace(self._role("a", "foo", "//ws"), "writes-env")
            )
        self.assertIn("changed more than `image`", "".join(logs.output))

    def test_build_workspace_omits_a_build_that_wrote_a_role_subclass_field(
        self, _: MagicMock
    ) -> None:
        role = _RoleWithExtraField(
            name="a",
            image="foo",
            resource=resource.SMALL,
            entrypoint="/bin/true",
            workspace=Workspace.from_str("//ws"),
        )
        with self._workspace_runner([]) as runner:
            with self.assertLogs("torchx.runner.api", level="WARNING") as logs:
                images = runner.build_workspace(
                    AppDef("ignored", roles=[role]), "writes-extra"
                )
            self.assertEqual({}, images)
        self.assertIn("changed more than `image`", "".join(logs.output))

    def test_build_workspace_omitted_role_still_rebuilds_on_submit(
        self, _: MagicMock
    ) -> None:
        builds: list[str] = []
        with self._workspace_runner(builds) as runner:
            images = runner.build_workspace(
                AppDef("ignored", roles=[self._role("a", "foo", "//ws")]), "writes-env"
            )
            other = AppDef("other", roles=[self._role("b", "foo", "//ws")])
            pin_workspace_images(other, images)

            self.assertEqual(Workspace.from_str("//ws"), other.roles[0].workspace)
            roles = runner.dryrun(other, "writes-env").request.roles

        self.assertEqual("//ws", roles[0].env["WORKSPACE_DIR"])
        self.assertEqual(["//ws", "//ws"], builds)

    def test_build_workspace_omits_a_pair_one_of_its_roles_must_rebuild(
        self, _: MagicMock
    ) -> None:
        app = AppDef(
            "ignored",
            roles=[self._role("a", "foo", "//ws"), self._role("b", "foo", "//ws")],
        )
        with self._workspace_runner([]) as runner:
            with self.assertLogs("torchx.runner.api", level="WARNING") as logs:
                images = runner.build_workspace(app, "writes-env-for-b")

        self.assertEqual({}, images)
        self.assertIn("role `b` cannot reuse its build", "".join(logs.output))

    def test_build_workspace_does_not_mutate_caller(self, _: MagicMock) -> None:
        app = AppDef("ignored", roles=[self._role("a", "foo", "//ws")])
        with self._workspace_runner([]) as runner:
            runner.build_workspace(app, "builds-img")

        self.assertEqual("foo", app.roles[0].image)
        self.assertEqual(Workspace.from_str("//ws"), app.roles[0].workspace)

    def test_build_workspace_with_non_deepcopyable_overrides(
        self, _: MagicMock
    ) -> None:
        """As in ``dryrun``: ``Role.overrides`` may hold values deepcopy chokes
        on (an APF fbpkg Future), and the built copy must SHARE the dict."""
        future: concurrent.futures.Future[str] = concurrent.futures.Future()
        role = self._role("a", "foo", "//ws")
        role.overrides = {"fbpkg": future}
        app = AppDef("ignored", roles=[role])
        sched = _BuildRecordingScheduler([])
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={"builds-img": lambda session_name, **kwargs: sched},
        ) as runner:
            images = runner.build_workspace(app, "builds-img")

        self.assertEqual({("foo", Workspace.from_str("//ws")): "built-1"}, images)
        self.assertIs(role.overrides, sched.built_roles[0].overrides)
        self.assertIsNot(role, sched.built_roles[0])

    def test_build_workspace_single_role(self, _: MagicMock) -> None:
        with self._workspace_runner([]) as runner:
            self.assertEqual(
                "built-1",
                runner.build_workspace(self._role("a", "foo", "//ws"), "builds-img"),
            )
            self.assertIsNone(
                runner.build_workspace(self._role("a", "prebuilt"), "builds-img")
            )

    def test_build_workspace_scheduler_without_workspace_support(
        self, _: MagicMock
    ) -> None:
        app = AppDef("ignored", roles=[self._role("a", "foo", "//ws")])
        with self._workspace_runner([]) as runner:
            self.assertEqual({}, runner.build_workspace(app, "no-workspace"))
            self.assertIsNone(
                runner.build_workspace(self._role("a", "foo", "//ws"), "no-workspace")
            )

    def test_build_workspace_pinned_onto_another_appdef_skips_rebuild(
        self, _: MagicMock
    ) -> None:
        builds: list[str] = []
        with self._workspace_runner(builds) as runner:
            images = runner.build_workspace(
                AppDef("ignored", roles=[self._role("a", "foo", "//ws")]),
                "builds-img",
            )
            other = AppDef(
                "other",
                roles=[self._role("b", "foo", "//ws"), self._role("c", "prebuilt")],
            )
            pin_workspace_images(other, images)

            self.assertEqual(["//ws"], builds)
            self.assertEqual("built-1", other.roles[0].image)
            self.assertIsNone(other.roles[0].workspace)
            self.assertEqual("prebuilt", other.roles[1].image)

            runner.dryrun(other, "builds-img")
            self.assertEqual(["//ws"], builds, "pinned role must not rebuild")

    def test_describe(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            metadata = {"a": "b", "c": "d"}
            role = Role(
                name="sleep",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="sleep",
                args=["60"],
            )
            app = AppDef("sleeper", roles=[role], metadata=metadata)

            app_handle = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            described = none_throws(runner.describe(app_handle))
            # describe() returns the submitted copy which additionally carries
            # the runner's env injection (TORCHX_*) and scheduler-side env
            # tweaks (e.g. local scheduler's PATH prepend); ignore env
            for role in described.roles:
                role.env.clear()
            self.assertEqual(app, described)
            # unknown app should return None
            self.assertIsNone(runner.describe("local_dir://session1/unknown_app"))

    def test_describe_native(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                name="sleep",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="sleep",
                args=["1"],
            )
            app = AppDef("sleeper", roles=[role])

            app_handle = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            info = none_throws(runner.describe_native(app_handle))

            _scheduler, _session_name, app_id = parse_app_handle(app_handle)
            self.assertEqual(app_id, info.request.app_id)
            self.assertEqual("local_dir", info._scheduler)
            self.assertIsNone(
                runner.describe_native("local_dir://test_session/unknown_app")
            )

    def test_describe_native_unsupported_scheduler(self, _: MagicMock) -> None:
        mock_scheduler = MagicMock(spec=Scheduler)
        mock_scheduler.describe_native.return_value = None

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "mock": cast(SchedulerFactory, lambda name, **kwargs: mock_scheduler)
            },
        ) as runner:
            self.assertIsNone(runner.describe_native("mock://test_session/some_app_id"))

    def test_status(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            role = Role(
                name="sleep",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="sleep",
                args=["60"],
            )
            app = AppDef("sleeper", roles=[role])
            app_handle = runner.run(app, scheduler="local_dir", cfg=self.cfg)
            app_status = none_throws(runner.status(app_handle))
            self.assertEqual(AppState.RUNNING, app_status.state)
            runner.cancel(app_handle)
            app_status = none_throws(runner.status(app_handle))
            self.assertEqual(AppState.CANCELLED, app_status.state)

    def test_status_unknown_app(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            self.assertIsNone(runner.status("local_dir://test_session/unknown_app_id"))

    @patch("json.dumps")
    def test_status_ui_url(self, json_dumps_mock: MagicMock, _: MagicMock) -> None:
        app_id = "test_app"
        json_dumps_mock.return_value = "{}"
        mock_scheduler = MagicMock()
        resp = DescribeAppResponse()
        resp.ui_url = "https://foobar"
        mock_scheduler.submit.return_value = app_id
        mock_scheduler.describe.return_value = resp

        with Runner(
            name="test_ui_url_session",
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: mock_scheduler
            },
        ) as runner:
            role = Role(
                "ignored",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="/bin/echo",
            )
            app_handle = runner.run(AppDef(app_id, roles=[role]), scheduler="local_dir")
            status = none_throws(runner.status(app_handle))
            self.assertEqual(resp.ui_url, status.ui_url)

    @patch("json.dumps")
    def test_status_structured_msg(
        self, json_dumps_mock: MagicMock, _: MagicMock
    ) -> None:
        app_id = "test_app"
        json_dumps_mock.return_value = "{}"
        mock_scheduler = MagicMock()
        resp = DescribeAppResponse()
        resp.structured_error_msg = '{"message": "test error"}'
        mock_scheduler.submit.return_value = app_id
        mock_scheduler.describe.return_value = resp

        with Runner(
            name="test_structured_msg",
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: mock_scheduler
            },
        ) as runner:
            role = Role(
                "ignored",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="/bin/echo",
            )
            app_handle = runner.run(AppDef(app_id, roles=[role]), scheduler="local_dir")
            status = none_throws(runner.status(app_handle))
            self.assertEqual(resp.structured_error_msg, status.structured_error_msg)

    def test_wait_unknown_app(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            self.assertIsNone(
                runner.wait(
                    "local_dir://test_session/unknown_app_id", wait_interval=0.1
                )
            )
            self.assertIsNone(
                runner.wait("local_dir://another_session/some_app", wait_interval=0.1)
            )

    def test_cancel(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            self.assertIsNone(runner.cancel("local_dir://test_session/unknown_app_id"))

    def test_delete(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            self.assertIsNone(runner.delete("local_dir://test_session/unknown_app_id"))

    def test_stop(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            self.assertIsNone(runner.stop("local_dir://test_session/unknown_app_id"))

    def test_log_lines_unknown_app(self, _: MagicMock) -> None:
        with self.get_runner() as runner:
            with self.assertRaises(UnknownAppException):
                runner.log_lines("local_dir://test_session/unknown", "trainer")

    def test_log_lines(self, _: MagicMock) -> None:
        app_id = "mock_app"

        scheduler_mock = MagicMock()
        scheduler_mock.describe.return_value = DescribeAppResponse(
            app_id, AppState.RUNNING
        )
        scheduler_mock.log_iter.return_value = iter(["hello", "world"])

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            role_name = "trainer"
            replica_id = 2
            regex = "QPS.*"
            since = datetime.datetime.now()
            until = datetime.datetime.now()
            lines = list(
                runner.log_lines(
                    f"local_dir://test_session/{app_id}",
                    role_name,
                    replica_id,
                    regex,
                    since,
                    until,
                )
            )

            self.assertEqual(["hello", "world"], lines)
            scheduler_mock.log_iter.assert_called_once_with(
                app_id, role_name, replica_id, regex, since, until, False, streams=None
            )

    def test_list(self, _: MagicMock) -> None:
        scheduler_mock = MagicMock()
        sched_list_return = [
            ListAppResponse(app_id="app_id1", state=AppState.RUNNING),
            ListAppResponse(app_id="app_id2", state=AppState.SUCCEEDED),
        ]
        scheduler_mock.list.return_value = sched_list_return
        apps_expected = [
            ListAppResponse(
                app_id="app_id1",
                app_handle="kubernetes://test_session/app_id1",
                state=AppState.RUNNING,
            ),
            ListAppResponse(
                app_id="app_id2",
                app_handle="kubernetes://test_session/app_id2",
                state=AppState.SUCCEEDED,
            ),
        ]
        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "kubernetes": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            apps = runner.list("kubernetes")
            self.assertEqual(apps, apps_expected)
            scheduler_mock.list.assert_called_once()

    @patch("json.dumps")
    def test_get_schedulers(self, json_dumps_mock: MagicMock, _: MagicMock) -> None:
        local_dir_sched_mock = MagicMock()
        json_dumps_mock.return_value = "{}"
        local_sched_mock = MagicMock()
        scheduler_factories = {
            "local_dir": lambda session_name, **kwargs: local_dir_sched_mock,
            "local": lambda session_name, **kwargs: local_sched_mock,
        }
        with Runner(
            name="test_session",
            scheduler_factories=scheduler_factories,
        ) as runner:
            role = Role(
                name="sleep",
                image=str(self.tmpdir),
                resource=resource.SMALL,
                entrypoint="sleep.sh",
                args=["60"],
            )
            app = AppDef("sleeper", roles=[role])
            runner.run(app, scheduler="local")
            local_sched_mock.schedule.assert_called_once()

    def test_run_from_module(self, _: str) -> None:
        runner = get_runner(name="test_session")
        app_args = ["--image", "dummy_image", "--script", "test.py"]
        with (
            patch.object(
                runner, "schedule", return_value=AppHandle("sample://torchx/app_handle")
            ),
            patch.object(runner, "dryrun") as dryrun_mock,
        ):
            _ = runner.run_component("dist.ddp", app_args, "local")
            args, kwargs = dryrun_mock.call_args
            actual_app = args[0]

        print(actual_app)
        self.assertEqual(actual_app.name, "test")
        self.assertEqual(1, len(actual_app.roles))
        self.assertEqual("test", actual_app.roles[0].name)

    def test_run_from_file_no_function_found(self, _: MagicMock) -> None:
        local_sched_mock = MagicMock()
        schedulers = {
            "local_dir": lambda session_name, **kwargs: local_sched_mock,
            "local": lambda session_name, **kwargs: local_sched_mock,
        }
        with Runner(name="test_session", scheduler_factories=schedulers) as runner:
            component_path = get_full_path("distributed.py")
            with patch.object(runner, "run"):
                with self.assertRaises(ComponentNotFoundException):
                    runner.run_component(
                        f"{component_path}:unknown_function", [], "local"
                    )

    def test_runner_context_manager(self, _: MagicMock) -> None:
        mock_scheduler = MagicMock()
        with patch(
            GET_SCHEDULER_FACTORIES,
            return_value={"local_dir": lambda name, **kwargs: mock_scheduler},
        ):
            with get_runner() as runner:
                # force schedulers to load
                runner.scheduler_run_opts("local_dir")
        mock_scheduler.close.assert_called_once()

    def test_runner_context_manager_with_error(self, _: MagicMock) -> None:
        mock_scheduler = MagicMock()
        with patch(
            GET_SCHEDULER_FACTORIES,
            return_value={"local_dir": lambda name, **kwargs: mock_scheduler},
        ):
            with self.assertRaisesRegex(RuntimeError, "foobar"):
                with get_runner():
                    raise RuntimeError("foobar")

    def test_runner_manual_close(self, _: MagicMock) -> None:
        mock_scheduler = MagicMock()
        with patch(
            GET_SCHEDULER_FACTORIES,
            return_value={"local_dir": lambda name, **kwargs: mock_scheduler},
        ):
            runner = get_runner()
            # force schedulers to load
            runner.scheduler_run_opts("local_dir")
            runner.close()

        mock_scheduler.close.assert_called_once()

        # can call close twice
        runner.close()

    def test_get_default_runner(self, _: MagicMock) -> None:
        runner = get_runner()
        self.assertEqual("torchx", runner._name)

    def test_runner_autodiscovers_schedulers(self, _: MagicMock) -> None:
        """Runner() auto-discovers plugins; explicit factories skip discovery."""
        mock_factory = MagicMock()
        with patch(
            GET_SCHEDULER_FACTORIES,
            return_value={"kubernetes": mock_factory},
        ) as mock_get:
            # No scheduler_factories → auto-discover
            with Runner(name="my_session") as runner:
                self.assertIn(
                    "kubernetes",
                    runner.scheduler_backends(),
                    "Runner should auto-discover schedulers when none are provided",
                )
            mock_get.assert_called()
            mock_get.reset_mock()

            # Explicit scheduler_factories → skip discovery
            with Runner(
                name="my_session",
                scheduler_factories={"local_cwd": mock_factory},
            ) as runner:
                self.assertIn("local_cwd", runner.scheduler_backends())
                self.assertNotIn(
                    "kubernetes",
                    runner.scheduler_backends(),
                    "explicit factories should skip auto-discovery",
                )
            mock_get.assert_not_called()

    def test_cfg_from_str(self, _: MagicMock) -> None:
        scheduler_mock = MagicMock()
        opts = runopts()
        opts.add("foo", type_=str, default="", help="")
        opts.add("test_key", type_=str, default="", help="")
        opts.add("default_time", type_=int, default=0, help="")
        opts.add("enable", type_=bool, default=True, help="")
        opts.add("disable", type_=bool, default=True, help="")
        opts.add("complex_list", type_=list[str], default=[], help="")
        scheduler_mock.run_opts.return_value = opts

        with Runner(
            name=SESSION_NAME,
            scheduler_factories={
                "local_dir": lambda session_name, **kwargs: scheduler_mock
            },
        ) as runner:
            self.assertDictEqual(
                {
                    "foo": "bar",
                    "test_key": "test_value",
                    "default_time": 42,
                    "enable": True,
                    "disable": False,
                    "complex_list": ["v1", "v2", "v3"],
                },
                runner.cfg_from_str(
                    "local_dir",
                    "foo=bar",
                    "test_key=test_value",
                    "default_time=42",
                    "enable=True,disable=False,complex_list=v1;v2;v3",
                ),
            )
