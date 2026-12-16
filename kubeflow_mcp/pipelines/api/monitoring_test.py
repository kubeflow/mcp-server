# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for list_pipeline_runs, get_pipeline_run and get_pipeline_logs."""

import http.client
import io
import urllib.request
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import pytest

from kubeflow_mcp.common.utils import PIPELINES_TOKEN_ENV, PIPELINES_UI_URL_ENV
from kubeflow_mcp.pipelines.api import monitoring
from kubeflow_mcp.pipelines.api.monitoring import (
    get_pipeline_logs,
    get_pipeline_run,
    list_pipeline_runs,
)
from kubeflow_mcp.pipelines.conftest import RUN_ID, ApiException, make_page, make_run, make_task


@pytest.fixture
def core_api(monkeypatch):
    api = MagicMock(name="CoreV1Api")
    monkeypatch.setattr(monitoring, "get_core_v1_api", lambda: api)
    return api


def make_pod(name: str, node: str | None = None, role: str | None = None) -> SimpleNamespace:
    annotations: dict[str, str] = {}
    if node is not None:
        annotations[monitoring.ARGO_NODE_ID_ANNOTATION] = node
    if role is not None:
        annotations[monitoring._ROLE_ANNOTATION] = role
    return SimpleNamespace(metadata=SimpleNamespace(name=name, annotations=annotations))


class TestListPipelineRuns:
    def test_passes_filters_and_lowercases_status(self, kfp_client):
        kfp_client.list_runs.return_value = make_page("runs", [make_run("FAILED")], token="n")

        result = list_pipeline_runs(pipeline="churn", experiment="exp", status="Failed", limit=5)

        data = result["data"]
        assert data["runs"][0]["state"] == "failed"
        assert data["runs"][0]["run_id"] == RUN_ID
        assert "parameters" not in data["runs"][0]
        assert data["has_more"] is True
        kfp_client.list_runs.assert_called_once_with(
            pipeline="churn", experiment="exp", status="failed", page_token="", page_size=5
        )

    def test_rejects_unknown_status(self, kfp_client):
        result = list_pipeline_runs(status="done")

        assert result["error_code"] == "VALIDATION_ERROR"
        assert "succeeded" in result["details"]["supported_statuses"]
        kfp_client.list_runs.assert_not_called()

    def test_rejects_file_path_as_pipeline(self, kfp_client):
        result = list_pipeline_runs(pipeline="p.yaml")

        assert result["error_code"] == "VALIDATION_ERROR"
        kfp_client.list_runs.assert_not_called()

    def test_missing_experiment_is_not_found(self, kfp_client):
        kfp_client.list_runs.side_effect = ValueError("Experiment not found: 'x'.")

        assert list_pipeline_runs(experiment="x")["error_code"] == "RESOURCE_NOT_FOUND"


class TestListPipelineRunsNamespaceFailClosed:
    """Listing applies the same fail-closed namespace check as get_pipeline_run.

    On standalone KFP the SDK lists runs across every experiment, including ones the
    direct read denies (empty experiment namespace with an allowlist configured).
    Unverifiable runs are dropped, never reported.
    """

    @staticmethod
    def _experiment_lookup(namespaces: dict[str, str | None]):
        return lambda experiment_id, **_: SimpleNamespace(
            experiment_id=experiment_id, namespace=namespaces.get(experiment_id)
        )

    def test_allowlist_hides_runs_that_get_pipeline_run_would_deny(self, kfp_client, monkeypatch):
        # Reviewer's live case: allowlist configured, experiment namespace empty.
        monkeypatch.setattr(
            "kubeflow_mcp.pipelines.api._common.get_allowed_namespaces", lambda: {"team-a"}
        )
        monkeypatch.setattr("kubeflow_mcp.core.policy.get_allowed_namespaces", lambda: {"team-a"})
        kfp_client._backend.experiment_api.experiment_service_get_experiment.side_effect = (
            self._experiment_lookup({"e-1": None})
        )
        kfp_client.list_runs.return_value = make_page("runs", [make_run("PENDING")])

        result = list_pipeline_runs(limit=5)

        data = result["data"]
        assert data["runs"] == []
        assert data["runs_filtered"] == 1
        assert data["has_more"] is False

    def test_runs_from_other_experiment_namespaces_are_dropped(self, kfp_client):
        leak = make_run("PENDING")
        leak.run_id = "aaaaaaaa-1111-2222-3333-444444444444"
        leak.experiment_id = "e-2"
        kfp_client.list_runs.return_value = make_page("runs", [make_run("PENDING"), leak])
        kfp_client._backend.experiment_api.experiment_service_get_experiment.side_effect = (
            self._experiment_lookup({"e-1": "team-a", "e-2": "team-b"})
        )

        result = list_pipeline_runs(limit=10)

        data = result["data"]
        assert [run["run_id"] for run in data["runs"]] == [RUN_ID]
        assert data["runs_filtered"] == 1
        assert data["namespace"] == "team-a"

    def test_standalone_without_allowlist_keeps_unnamespaced_runs(self, kfp_client):
        # No allowlist configured (conftest default): empty experiment namespace is
        # the standalone single-user deployment, not an exposure.
        kfp_client._backend.experiment_api.experiment_service_get_experiment.side_effect = (
            self._experiment_lookup({"e-1": None})
        )
        kfp_client.list_runs.return_value = make_page("runs", [make_run("PENDING")])

        result = list_pipeline_runs()

        data = result["data"]
        assert [run["run_id"] for run in data["runs"]] == [RUN_ID]
        assert "runs_filtered" not in data

    def test_experiment_lookup_failure_fails_closed(self, kfp_client):
        kfp_client._backend.experiment_api.experiment_service_get_experiment.side_effect = (
            ApiException(403, "Forbidden")
        )
        kfp_client.list_runs.return_value = make_page("runs", [make_run("PENDING")])

        result = list_pipeline_runs()

        data = result["data"]
        assert data["runs"] == []
        assert data["runs_filtered"] == 1


class TestGetPipelineRun:
    def test_returns_details_and_failed_next_steps(self, kfp_client):
        kfp_client.get_run.return_value = make_run(
            "FAILED",
            error="task train failed",
            tasks=[make_task("prep", pod="prep-pod"), make_task("train", "FAILED", "train-pod")],
        )

        data = get_pipeline_run(RUN_ID)["data"]

        assert data["state"] == "failed"
        assert data["error"] == "task train failed"
        assert data["parameters"] == {"lr": 0.01}
        assert [t["name"] for t in data["tasks"]] == ["prep", "train"]
        assert data["tasks"][1]["state"] == "failed"
        assert "pipeline_spec" not in data
        assert any("get_pipeline_logs" in s for s in data["next_steps"])
        # Hints never tell the agent to skip the preview.
        assert not any("confirmed=True" in s for s in data["next_steps"])

    def test_running_run_suggests_polling(self, kfp_client):
        kfp_client.get_run.return_value = make_run("RUNNING")

        data = get_pipeline_run(RUN_ID)["data"]

        assert data["next_steps"] == [f"get_pipeline_run(run_id='{RUN_ID}') again to follow it"]

    def test_missing_run_is_not_found(self, kfp_client):
        kfp_client.get_run.side_effect = ApiException(404, "Not Found")

        assert get_pipeline_run(RUN_ID)["error_code"] == "RESOURCE_NOT_FOUND"

    @pytest.mark.parametrize("run_id", ["", "abc", "../etc", RUN_ID + "x", RUN_ID + "\n", None])
    def test_rejects_malformed_run_id(self, kfp_client, run_id):
        result = get_pipeline_run(run_id)

        assert result["error_code"] == "VALIDATION_ERROR"
        kfp_client.get_run.assert_not_called()

    def test_exposes_task_timing_execution_and_artifact_ids(self, kfp_client: MagicMock) -> None:
        start = datetime(2026, 10, 20, 9, 31, tzinfo=timezone.utc)
        end = datetime(2026, 10, 20, 9, 45, tzinfo=timezone.utc)
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED",
            tasks=[
                make_task(
                    "train",
                    pod="train-pod",
                    execution_id="99",
                    start_time=start,
                    end_time=end,
                    inputs={"dataset": SimpleNamespace(artifact_ids=["1"])},
                    outputs={"model": SimpleNamespace(artifact_ids=["2", "3"])},
                )
            ],
        )

        data = get_pipeline_run(RUN_ID)["data"]

        task = data["tasks"][0]
        assert task["execution_id"] == "99"
        assert task["start_time"] == "2026-10-20T09:31:00+00:00"
        assert task["end_time"] == "2026-10-20T09:45:00+00:00"
        assert task["inputs"] == {"dataset": ["1"]}
        assert task["outputs"] == {"model": ["2", "3"]}
        assert task["artifacts_truncated"] is False


class TestGetPipelineLogs:
    def _run(self):
        return make_run(
            "FAILED",
            tasks=[
                make_task("prep", pod="prep-pod"),
                make_task("train", "FAILED", "train-pod", children=["train-child"]),
            ],
        )

    def test_reads_main_container_of_each_task_pod(self, kfp_client, core_api):
        kfp_client.get_run.return_value = self._run()
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kw: f"log of {name}"

        data = get_pipeline_logs(RUN_ID, tail_lines=50)["data"]

        assert [(p["task"], p["pod"]) for p in data["pods"]] == [
            ("prep", "prep-pod"),
            ("train", "train-pod"),
            ("train", "train-child"),
        ]
        assert data["pods"][1]["logs"] == "log of train-pod"
        assert data["tasks"] == ["prep", "train"]
        assert data["pods_truncated"] is False
        call = core_api.read_namespaced_pod_log.call_args_list[0].kwargs
        assert call["namespace"] == "team-a"
        assert call["container"] == "main"
        assert call["tail_lines"] == 50

    def test_resolves_argo_node_ids_and_prefers_launcher_pods(self, kfp_client, core_api):
        run = make_run(
            tasks=[
                make_task("prep", pod="node-prep"),
                make_task("train", pod="node-train"),
            ]
        )
        run.run_id = None
        kfp_client.get_run.return_value = run
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[
                SimpleNamespace(
                    metadata=SimpleNamespace(
                        name="prep-system-container-impl-hash",
                        annotations={
                            monitoring.ARGO_NODE_ID_ANNOTATION: "node-prep",
                            monitoring._ROLE_ANNOTATION: "launcher",
                        },
                    )
                ),
                SimpleNamespace(
                    metadata=SimpleNamespace(
                        name="train-system-container-driver-hash",
                        annotations={
                            monitoring.ARGO_NODE_ID_ANNOTATION: "node-train",
                            monitoring._ROLE_ANNOTATION: "driver",
                        },
                    )
                ),
                SimpleNamespace(
                    metadata=SimpleNamespace(
                        name="train-system-container-impl-hash",
                        annotations={
                            monitoring.ARGO_NODE_ID_ANNOTATION: "node-train",
                            monitoring._ROLE_ANNOTATION: "launcher",
                        },
                    )
                ),
            ]
        )
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kwargs: name

        data = get_pipeline_logs(RUN_ID)["data"]

        assert [pod["pod"] for pod in data["pods"]] == [
            "prep-system-container-impl-hash",
            "train-system-container-impl-hash",
        ]
        core_api.list_namespaced_pod.assert_called_once_with(
            namespace="team-a",
            label_selector=f"{monitoring.RUN_ID_LABEL}={RUN_ID}",
            _request_timeout=monitoring.K8S_TIMEOUT,
        )

    def test_pod_listing_failure_is_reported(self, kfp_client, core_api):
        kfp_client.get_run.return_value = self._run()
        core_api.list_namespaced_pod.side_effect = ApiException(403, "Forbidden")

        result = get_pipeline_logs(RUN_ID)

        assert result["error_code"] == "PERMISSION_DENIED"
        assert "resolve pods" in result["error"]
        core_api.read_namespaced_pod_log.assert_not_called()

    def test_task_filter(self, kfp_client, core_api):
        kfp_client.get_run.return_value = self._run()
        core_api.read_namespaced_pod_log.return_value = "x"

        data = get_pipeline_logs(RUN_ID, task="prep")["data"]

        assert [p["pod"] for p in data["pods"]] == ["prep-pod"]

    def test_unknown_task_lists_known_tasks(self, kfp_client, core_api):
        kfp_client.get_run.return_value = self._run()

        result = get_pipeline_logs(RUN_ID, task="deploy")

        assert result["error_code"] == "RESOURCE_NOT_FOUND"
        assert result["details"]["tasks"] == ["prep", "train"]
        core_api.read_namespaced_pod_log.assert_not_called()

    def test_falls_back_to_default_container(self, kfp_client, core_api):
        kfp_client.get_run.return_value = make_run(tasks=[make_task("drv", pod="driver-pod")])
        core_api.read_namespaced_pod_log.side_effect = [ApiException(400), "driver log"]

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["logs"] == "driver log"
        assert "container" not in core_api.read_namespaced_pod_log.call_args_list[1].kwargs

    def test_cleaned_up_pod_is_reported_not_raised(self, kfp_client, core_api):
        kfp_client.get_run.return_value = make_run(tasks=[make_task("t", pod="gone-pod")])
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["error"] == "pod no longer exists"

    def test_bounds_pods_and_characters(self, kfp_client, core_api):
        tasks = [make_task(f"t{i}", pod=f"pod-{i}") for i in range(monitoring.MAX_LOG_PODS + 3)]
        kfp_client.get_run.return_value = make_run(tasks=tasks)
        core_api.read_namespaced_pod_log.return_value = "y" * 50_000

        data = get_pipeline_logs(RUN_ID)["data"]

        assert len(data["pods"]) == monitoring.MAX_LOG_PODS
        assert data["pods_truncated"] is True
        total = sum(len(p["logs"]) for p in data["pods"])
        assert total <= monitoring.MAX_LOG_CHARS + 100 * monitoring.MAX_LOG_PODS

    def test_skips_pod_names_that_are_not_valid(self, kfp_client, core_api):
        kfp_client.get_run.return_value = make_run(tasks=[make_task("t", pod="../../etc")])

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["error"] == "invalid pod name"
        core_api.read_namespaced_pod_log.assert_not_called()

    @pytest.mark.parametrize("tail_lines", [0, 1001, -5, True])
    def test_rejects_tail_lines_out_of_range(self, kfp_client, tail_lines):
        assert get_pipeline_logs(RUN_ID, tail_lines=tail_lines)["error_code"] == "VALIDATION_ERROR"
        kfp_client.get_run.assert_not_called()

    def test_dag_structure_launcher_pod_is_found_when_driver_pod_is_gone(
        self, kfp_client, core_api
    ):
        # Live-tested failure: task="work" answered 'pod no longer exists' (its
        # recorded DAG driver pod was cleaned up) while the task's launcher pod still
        # held the logs.
        run = make_run(
            tasks=[
                make_task("work", "FAILED", pod="work-driver-node", children=["work-launch-node"]),
            ]
        )
        kfp_client.get_run.return_value = run
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("work-executor-pod", node="work-launch-node", role="launcher")]
        )

        def read_log(name, **kwargs):
            if name == "work-driver-node":
                raise ApiException(404, "Not Found")
            return name

        core_api.read_namespaced_pod_log.side_effect = read_log

        data = get_pipeline_logs(RUN_ID, task="work")["data"]

        # The launcher pod is read first; the stale recorded ID is reported after.
        assert [(p["task"], p["pod"]) for p in data["pods"]] == [
            ("work", "work-executor-pod"),
            ("work", "work-driver-node"),
        ]
        assert data["pods"][0]["logs"] == "work-executor-pod"
        assert data["pods"][1]["error"] == "pod no longer exists"

    def test_task_filter_matches_executor_child_when_parent_task_id_and_pod_name_are_empty(
        self, kfp_client, core_api
    ):
        work = make_task("work", "FAILED", pod="work-driver-node", task_id="task-104")
        work.child_tasks = [SimpleNamespace(task_id="task-209", pod_name=None)]
        train = make_task("train", "FAILED", pod="train-driver-node", task_id="task-105")
        train.child_tasks = [SimpleNamespace(task_id="task-210", pod_name=None)]
        run = make_run(
            tasks=[
                work,
                train,
                make_task(
                    "executor",
                    pod=None,
                    children=["work-launch-node"],
                    task_id="task-209",
                    parent_task_id="",
                ),
                make_task(
                    "executor",
                    pod=None,
                    children=["train-launch-node"],
                    task_id="task-210",
                    parent_task_id="",
                ),
            ]
        )
        kfp_client.get_run.return_value = run
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[
                make_pod("work-launcher-pod", node="work-launch-node", role="launcher"),
                make_pod("train-launcher-pod", node="train-launch-node", role="launcher"),
            ]
        )
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kwargs: f"logs:{name}"

        unfiltered = get_pipeline_logs(RUN_ID)["data"]
        data = get_pipeline_logs(RUN_ID, task="work")["data"]

        assert [pod["pod"] for pod in data["pods"]] == [
            "work-launcher-pod",
            "work-driver-node",
        ]
        assert data["pods"][0]["logs"] == next(
            pod["logs"] for pod in unfiltered["pods"] if pod["pod"] == "work-launcher-pod"
        )
        assert "train-launcher-pod" not in [pod["pod"] for pod in data["pods"]]
        assert data["tasks"] == ["train", "work"]

    def test_dag_driver_entries_cannot_exhaust_the_pod_cap(self, kfp_client, core_api):
        tasks = [make_task(f"driver-step-{i}", "FAILED", pod=f"driver-node-{i}") for i in range(12)]
        tasks.append(make_task("work", "FAILED", pod="work-own-node"))
        kfp_client.get_run.return_value = make_run(tasks=tasks)
        pods = [make_pod(f"driver-pod-{i}", node=f"driver-node-{i}") for i in range(12)]
        pods.append(make_pod("work-launcher-pod", node="work-own-node", role="launcher"))
        core_api.list_namespaced_pod.return_value = SimpleNamespace(items=pods)
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kw: name

        data = get_pipeline_logs(RUN_ID)["data"]

        # The launcher pod wins a read slot even though the run recorded it last.
        assert data["pods"][0]["task"] == "work"
        assert data["pods"][0]["pod"] == "work-launcher-pod"
        assert data["pods"][0]["logs"] == "work-launcher-pod"
        assert "work" in data["tasks"]
        assert len(data["pods"]) == monitoring.MAX_LOG_PODS
        assert data["pods_truncated"] is True

    def test_same_pod_recorded_by_task_and_child_is_read_once(self, kfp_client, core_api):
        run = make_run(
            tasks=[
                make_task("parent", pod=None, children=["shared-node"]),
                make_task("work", "FAILED", pod="shared-node"),
            ]
        )
        kfp_client.get_run.return_value = run
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("shared-executor-pod", node="shared-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kw: name

        data = get_pipeline_logs(RUN_ID)["data"]

        assert [(p["task"], p["pod"]) for p in data["pods"]] == [("parent", "shared-executor-pod")]
        assert core_api.read_namespaced_pod_log.call_count == 1


@pytest.mark.parametrize(
    ("node_name", "expected"),
    [
        ("wf(0).root(0).evaluate-model(0).executor(0)", "evaluate-model"),
        ("wf(0).root(0).train-model-driver(0)", "train-model-driver"),
        ("wf(0).root-driver(0)", "root-driver"),
        ("executor(0)", "executor"),
        ("", None),
        (None, None),
    ],
)
def test_task_from_node_name(node_name, expected):
    assert monitoring._task_from_node_name(node_name) == expected


class TestKfpV2LogsLiveShape:
    """The shape a KFP 2.17 run has on a real cluster (seen on EKS, Nov 2026).

    KFP records each launcher pod under a task called ``executor`` and the user's task
    (``evaluate-model``) as a DAG node that has no pod of its own.
    """

    @staticmethod
    def _live_pod(name, node, role, node_name):
        pod = make_pod(name, node=node, role=role)
        pod.metadata.annotations[monitoring._NODE_NAME_ANNOTATION] = node_name
        return pod

    def _setup(self, kfp_client, core_api, log="user output"):
        run = make_run(
            "SUCCEEDED",
            tasks=[
                make_task("evaluate-model", pod="wf-dag-eval"),
                make_task("evaluate-model-driver", pod="wf-drv-eval"),
                make_task("executor", pod="wf-launch-eval"),
                make_task("train-model", pod="wf-dag-train"),
                make_task("executor", pod="wf-launch-train"),
            ],
        )
        kfp_client.get_run.return_value = run
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[
                self._live_pod(
                    "wf-system-container-impl-1",
                    "wf-launch-eval",
                    "launcher",
                    "wf(0).root(0).evaluate-model(0).executor(0)",
                ),
                self._live_pod(
                    "wf-system-container-impl-2",
                    "wf-launch-train",
                    "launcher",
                    "wf(0).root(0).train-model(0).executor(0)",
                ),
                self._live_pod(
                    "wf-system-container-driver-1",
                    "wf-drv-eval",
                    "driver",
                    "wf(0).root(0).evaluate-model-driver(0)",
                ),
            ]
        )
        core_api.read_namespaced_pod_log.side_effect = lambda name, **kw: f"{name}: {log}"

    @pytest.mark.parametrize("task", ["evaluate-model", "evaluate-model(0)"])
    def test_task_filter_finds_the_launcher_pod(self, kfp_client, core_api, task):
        self._setup(kfp_client, core_api)

        data = get_pipeline_logs(RUN_ID, task=task)["data"]

        assert data["pods"][0] == {
            "task": "evaluate-model",
            "pod": "wf-system-container-impl-1",
            "logs": "wf-system-container-impl-1: user output",
        }
        # The DAG node has no pod; it is reported without an API read.
        assert data["pods"][1] == {
            "task": "evaluate-model",
            "pod": "wf-dag-eval",
            "error": "pod no longer exists",
        }
        read = [c.kwargs["name"] for c in core_api.read_namespaced_pod_log.call_args_list]
        assert read == ["wf-system-container-impl-1"]

    def test_launcher_pods_are_named_after_their_task(self, kfp_client, core_api):
        self._setup(kfp_client, core_api)

        data = get_pipeline_logs(RUN_ID)["data"]

        named = {p["pod"]: p["task"] for p in data["pods"] if "logs" in p}
        assert named == {
            "wf-system-container-impl-1": "evaluate-model",
            "wf-system-container-impl-2": "train-model",
            "wf-system-container-driver-1": "evaluate-model-driver",
        }

    def test_budget_is_shared_only_by_pods_that_are_read(self, kfp_client, core_api):
        self._setup(kfp_client, core_api, log="x" * 50_000)

        data = get_pipeline_logs(RUN_ID)["data"]

        read = [p for p in data["pods"] if "logs" in p]
        assert len(read) == 3
        # Two pod-less DAG nodes take no share: each read pod gets a third, not a fifth.
        for pod in read:
            assert len(pod["logs"]) >= monitoring.MAX_LOG_CHARS // 3


class _FakeHttpResponse(io.BytesIO):
    """Minimal ``urllib`` response stub supporting streaming ``readline`` and headers."""

    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_type: str = "text/plain; charset=utf-8",
    ) -> None:
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class TestGetPipelineLogsArchivedFallback:
    def _mock_opener(
        self,
        monkeypatch: pytest.MonkeyPatch,
        side_effect: Any,
    ) -> MagicMock:
        opener = MagicMock(name="OpenerDirector")
        opener.open.side_effect = side_effect
        monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: opener)
        return opener

    def test_deleted_pod_without_ui_url_returns_hint(
        self, kfp_client: MagicMock, core_api: MagicMock
    ) -> None:
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["error"] == "pod no longer exists"
        assert "get_pipeline_run" in data["hint"]
        assert PIPELINES_UI_URL_ENV in data["hint"]

    def test_deleted_pod_falls_back_to_kfp_ui_archived_logs(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com/pipeline/")
        monkeypatch.setenv(PIPELINES_TOKEN_ENV, "tok-123")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        captured: dict[str, Any] = {}

        def fake_open(req: urllib.request.Request, timeout: int) -> _FakeHttpResponse:
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["timeout"] = timeout
            return _FakeHttpResponse(b"line1\nline2\nline3\nline4\n")

        self._mock_opener(monkeypatch, fake_open)

        data = get_pipeline_logs(RUN_ID, tail_lines=2)["data"]

        assert data["pods"][0] == {
            "task": "train",
            "pod": "gone-pod",
            "logs": "line3\nline4\n",
            "source": "archived",
        }
        assert "hint" not in data
        parsed_url = urlparse(captured["url"])
        assert parsed_url.scheme == "https"
        assert parsed_url.netloc == "kfp-ui.example.com"
        assert parsed_url.path == "/pipeline/k8s/pod/logs"
        assert parse_qs(parsed_url.query) == {
            "podname": ["gone-pod"],
            "runid": [RUN_ID],
            "podnamespace": ["team-a"],
            "createdat": ["2026-10-20"],
        }
        assert captured["headers"]["Authorization"] == "Bearer tok-123"
        assert captured["headers"]["Accept"] == "text/plain"
        assert captured["timeout"] == monitoring.K8S_TIMEOUT

    def test_http_ui_url_withholds_bearer_token(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "http://ml-pipeline-ui.kubeflow:80")
        monkeypatch.setenv(PIPELINES_TOKEN_ENV, "tok-secret")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        captured_headers: dict[str, str] = {}

        def fake_open(req: urllib.request.Request, timeout: int) -> _FakeHttpResponse:
            captured_headers.update(dict(req.header_items()))
            return _FakeHttpResponse(b"internal log\n")

        self._mock_opener(monkeypatch, fake_open)

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["logs"] == "internal log\n"
        assert "Authorization" not in captured_headers

    def test_http_ui_url_401_explains_https_requirement_for_token(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "http://ml-pipeline-ui.kubeflow:80")
        monkeypatch.setenv(PIPELINES_TOKEN_ENV, "tok-secret")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)
        self._mock_opener(
            monkeypatch,
            HTTPError("http://ml-pipeline-ui.kubeflow/k8s/pod/logs", 401, "Unauthorized", {}, None),
        )

        data = get_pipeline_logs(RUN_ID)["data"]

        assert "HTTPS" in data["pods"][0]["error"]
        assert "get_pipeline_run" in data["hint"]

    def test_uppercase_https_sends_bearer_token(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "HTTPS://kfp-ui.example.com/pipeline/")
        monkeypatch.setenv(PIPELINES_TOKEN_ENV, "tok-upper")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)
        captured_headers: dict[str, str] = {}

        def fake_open(req: urllib.request.Request, timeout: int) -> _FakeHttpResponse:
            captured_headers.update(dict(req.header_items()))
            return _FakeHttpResponse(b"ok\n")

        self._mock_opener(monkeypatch, fake_open)

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["logs"] == "ok\n"
        assert captured_headers["Authorization"] == "Bearer tok-upper"

    def test_unicode_error_and_short_content_length_contained_per_pod(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING",
            tasks=[
                make_task("prep", pod="prep-node"),
                make_task("train", pod="train-node"),
            ],
        )
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("train-launcher", node="train-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.return_value = "live train log"

        self._mock_opener(monkeypatch, UnicodeError("label too long"))
        data_unicode = get_pipeline_logs(RUN_ID)["data"]
        by_pod = {p["pod"]: p for p in data_unicode["pods"]}
        assert by_pod["train-launcher"]["logs"] == "live train log"
        assert "UnicodeError" in by_pod["prep-node"]["error"]

        short_resp = _FakeHttpResponse(b"abc")
        short_resp.headers["Content-Length"] = "100"
        self._mock_opener(monkeypatch, lambda req, timeout: short_resp)
        data_short = get_pipeline_logs(RUN_ID)["data"]
        by_pod_short = {p["pod"]: p for p in data_short["pods"]}
        assert by_pod_short["train-launcher"]["logs"] == "live train log"
        assert "ended early" in by_pod_short["prep-node"]["error"]

    def test_live_pod_does_not_call_archived_endpoint(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING", tasks=[make_task("train", pod="live-pod")]
        )
        core_api.read_namespaced_pod_log.return_value = "live output"
        opener = self._mock_opener(monkeypatch, AssertionError("should not be called"))

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0] == {"task": "train", "pod": "live-pod", "logs": "live output"}
        opener.open.assert_not_called()

    def test_partially_cleaned_run_recovers_missing_pod_from_archive(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING",
            tasks=[
                make_task("prep", pod="prep-node"),
                make_task("train", pod="train-node"),
            ],
        )
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("train-launcher", node="train-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.return_value = "live train log"
        self._mock_opener(
            monkeypatch,
            lambda req, timeout: _FakeHttpResponse(b"archived prep log\n"),
        )

        data = get_pipeline_logs(RUN_ID)["data"]

        by_pod = {p["pod"]: p for p in data["pods"]}
        assert by_pod["train-launcher"] == {
            "task": "train",
            "pod": "train-launcher",
            "logs": "live train log",
        }
        assert by_pod["prep-node"] == {
            "task": "prep",
            "pod": "prep-node",
            "logs": "archived prep log\n",
            "source": "archived",
        }
        assert "hint" not in data

    @pytest.mark.parametrize(
        ("outcome", "expected_fragment"),
        [
            (
                HTTPError("https://kfp-ui.example.com/k8s/pod/logs", 404, "Not Found", {}, None),
                "pod no longer exists",
            ),
            (
                _FakeHttpResponse(b"<html>login</html>", content_type="text/html; charset=utf-8"),
                "pod no longer exists",
            ),
            (
                HTTPError("https://kfp-ui.example.com/k8s/pod/logs", 403, "Forbidden", {}, None),
                "unauthorized (HTTP 403)",
            ),
            (URLError("connection refused"), "URLError"),
            (_FakeHttpResponse(b"error", status=503), "HTTP 503"),
        ],
    )
    def test_archived_fallback_degrades_on_error_html_or_non_200(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        outcome: Any,
        expected_fragment: str,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        def fake_open(req: urllib.request.Request, timeout: int) -> Any:
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        self._mock_opener(monkeypatch, fake_open)

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["error"].startswith("pod no longer exists")
        assert expected_fragment in data["pods"][0]["error"]
        assert "source" not in data["pods"][0]
        assert "get_pipeline_run" in data["hint"]
        assert "archiveLogs" in data["hint"]

    def test_incomplete_read_is_contained_to_single_pod(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING",
            tasks=[
                make_task("prep", pod="prep-node"),
                make_task("train", pod="train-node"),
            ],
        )
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("train-launcher", node="train-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.return_value = "live train log"

        class _TruncatedStream(_FakeHttpResponse):
            def readline(self, size: int | None = -1) -> bytes:
                raise http.client.IncompleteRead(b"partial")

        self._mock_opener(monkeypatch, lambda req, timeout: _TruncatedStream(b""))

        data = get_pipeline_logs(RUN_ID)["data"]

        by_pod = {p["pod"]: p for p in data["pods"]}
        assert by_pod["train-launcher"]["logs"] == "live train log"
        assert "IncompleteRead" in by_pod["prep-node"]["error"]

    def test_missing_pod_without_archive_does_not_shrink_live_pod_budget(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING",
            tasks=[
                make_task("prep", pod="prep-node"),
                make_task("train", pod="train-node"),
            ],
        )
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("train-launcher", node="train-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.return_value = "x" * 20_000
        self._mock_opener(
            monkeypatch,
            HTTPError("https://kfp-ui.example.com/k8s/pod/logs", 404, "Not Found", {}, None),
        )

        data = get_pipeline_logs(RUN_ID)["data"]

        by_pod = {p["pod"]: p for p in data["pods"]}
        assert by_pod["prep-node"]["error"] == "pod no longer exists"
        assert len(by_pod["train-launcher"]["logs"]) >= monitoring.MAX_LOG_CHARS

    def test_no_redirect_handler_refuses_redirects(self) -> None:
        handler = monitoring._NoRedirectHandler()
        req = urllib.request.Request("https://kfp-ui.example.com/k8s/pod/logs")
        with pytest.raises(HTTPError, match="Redirect refused"):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com")

    def test_archived_log_respects_byte_cap_and_marks_truncation(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        monkeypatch.setattr(monitoring, "MAX_ARCHIVED_LOG_BYTES", 32)
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)
        self._mock_opener(monkeypatch, lambda req, timeout: _FakeHttpResponse(b"a" * 200))

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["source"] == "archived"
        assert len(data["pods"][0]["logs"]) == 32
        assert data["pods"][0]["archive_truncated"] is True
        assert (
            "not the final tail" in data["pods"][0]["note"]
            or "rather than the final tail" in data["pods"][0]["note"]
        )

    def test_invalid_pod_name_never_calls_archived_endpoint(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("t", pod="../../etc")]
        )
        opener = self._mock_opener(monkeypatch, AssertionError("should not be called"))

        data = get_pipeline_logs(RUN_ID)["data"]

        assert data["pods"][0]["error"] == "invalid pod name"
        opener.open.assert_not_called()

    def test_archived_fallback_enforces_total_time_budget_across_pods(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "RUNNING",
            tasks=[
                make_task("train", pod="train-node"),
                make_task("step-1", pod="missing-1"),
                make_task("step-2", pod="missing-2"),
                make_task("step-3", pod="missing-3"),
            ],
        )
        core_api.list_namespaced_pod.return_value = SimpleNamespace(
            items=[make_pod("train-launcher", node="train-node", role="launcher")]
        )
        core_api.read_namespaced_pod_log.return_value = "live train log"

        now = [100.0]
        monkeypatch.setattr(monitoring.time, "monotonic", lambda: now[0])

        seen_timeouts: list[float] = []

        def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
            seen_timeouts.append(timeout)
            if "missing-1" in req.full_url:
                now[0] = 108.0
                return _FakeHttpResponse(b"step 1 archived\n")
            now[0] = 111.0
            raise TimeoutError("slow kfp ui")

        self._mock_opener(monkeypatch, fake_open)

        data = get_pipeline_logs(RUN_ID)["data"]

        by_pod = {p["pod"]: p for p in data["pods"]}
        assert by_pod["train-launcher"]["logs"] == "live train log"
        assert by_pod["missing-1"]["logs"] == "step 1 archived\n"
        assert "TimeoutError" in by_pod["missing-2"]["error"]
        assert "time budget" in by_pod["missing-3"]["error"]
        assert seen_timeouts == [5.0, 2.0]

    def test_archived_stream_stops_when_budget_expires_mid_stream(
        self,
        kfp_client: MagicMock,
        core_api: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(PIPELINES_UI_URL_ENV, "https://kfp-ui.example.com")
        kfp_client.get_run.return_value = make_run(
            "SUCCEEDED", tasks=[make_task("train", pod="gone-pod")]
        )
        core_api.read_namespaced_pod_log.side_effect = ApiException(404)

        now = [100.0]
        monkeypatch.setattr(monitoring.time, "monotonic", lambda: now[0])

        class _SlowStream(_FakeHttpResponse):
            def readline(self, size: int | None = -1) -> bytes:
                now[0] += 15.0
                return b"trickle\n"

        self._mock_opener(monkeypatch, lambda req, timeout: _SlowStream(b""))

        data = get_pipeline_logs(RUN_ID)["data"]

        assert "time budget" in data["pods"][0]["error"]
        assert "source" not in data["pods"][0]
