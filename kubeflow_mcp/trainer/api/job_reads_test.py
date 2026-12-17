# Copyright The Kubeflow Authors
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

"""Exercise SDK job hydration with Kubernetes I/O stubbed at the API boundary."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest
from kubeflow.trainer import TrainerClient
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
from kubeflow.trainer.constants import constants
from kubernetes.client.exceptions import ApiException

from kubeflow_mcp.common.utils import K8S_TIMEOUT
from kubeflow_mcp.trainer.api import discovery, monitoring


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> KubernetesBackend:
    # Skip kubeconfig and control-plane discovery. Use the real SDK methods
    # for job conversion, including namespaced then cluster runtime lookup.
    backend = object.__new__(KubernetesBackend)
    backend.namespace = "team-a"
    backend.custom_api = MagicMock()
    backend.core_api = MagicMock()
    client = object.__new__(TrainerClient)
    client.backend = backend
    for module in (discovery, monitoring):
        monkeypatch.setattr(module, "get_trainer_client_for_namespace", lambda namespace: client)
    monkeypatch.setattr(discovery, "get_training_pod_diagnostics", lambda *args: {})
    monkeypatch.setattr(monitoring, "get_core_v1_api", lambda: backend.core_api)

    history = {
        "metadata": {
            "name": "history",
            "namespace": "team-a",
            "creationTimestamp": "2026-06-01T00:00:00Z",
        },
        "spec": {"runtimeRef": {"name": "removed"}},
        "status": {
            "conditions": [
                {
                    "type": "Complete",
                    "status": "True",
                    "reason": "Done",
                    "message": "done",
                    "lastTransitionTime": "2026-06-02T00:00:00Z",
                }
            ]
        },
    }
    healthy = {
        "metadata": {
            "name": "healthy",
            "namespace": "team-a",
            "creationTimestamp": "2026-06-03T00:00:00Z",
        },
        "spec": {"runtimeRef": {"name": "ok"}, "trainer": {"numNodes": 1}},
    }
    backend.custom_api.list_namespaced_custom_object.return_value.get.return_value = {
        "items": [history, healthy]
    }

    def get(group: str, version: str, namespace: str, plural: str, name: str, **kwargs: Any) -> Any:
        assert namespace == "team-a"
        if plural == "trainjobs" and name == "history":
            return MagicMock(get=MagicMock(return_value=history))
        raise ApiException(status=404)

    backend.custom_api.get_namespaced_custom_object.side_effect = get
    backend.custom_api.get_cluster_custom_object.side_effect = ApiException(status=404)
    resolve = backend.get_runtime

    def get_runtime(name: str) -> Any:
        if name == "ok":
            return SimpleNamespace(name=name, trainer=SimpleNamespace(command=("train",)))
        return resolve(name)

    monkeypatch.setattr(backend, "get_runtime", get_runtime)
    pod = {
        "metadata": {
            "name": "history-node-0-xyz",
            "labels": {
                constants.JOBSET_RJOB_NAME_LABEL: "node",
                constants.JOB_INDEX_LABEL: "0",
            },
        },
        "spec": {"containers": [{"name": "node", "image": "test"}]},
        "status": {"phase": "Succeeded"},
    }
    backend.core_api.list_namespaced_pod.return_value.items = []
    backend.core_api.list_namespaced_pod.return_value.get.return_value.to_dict.return_value = {
        "items": [pod]
    }
    return backend


def test_mixed_list_preserves_order_totals_and_filters(backend: KubernetesBackend) -> None:
    page = discovery.list_training_jobs(namespace="team-a", limit=1)["data"]
    assert page["total"] == 2 and page["has_more"]
    assert [job["name"] for job in page["jobs"]] == ["healthy"]
    backend.custom_api.list_namespaced_custom_object.assert_called_once()
    assert backend.core_api.list_namespaced_pod.call_count == 2
    completed = discovery.list_training_jobs(namespace="team-a", status="Complete")["data"]
    assert completed["total"] == 1
    assert completed["jobs"][0]["runtime"] == {"name": "removed"}


def test_job_retains_status_and_steps_without_runtime_defaults(backend: KubernetesBackend) -> None:
    job = discovery.get_training_job("history", namespace="team-a")["data"]
    assert job["status"] == "Complete"
    assert job["runtime"] == {"name": "removed"}
    assert job["steps"][0]["pod"] == "history-node-0-xyz"
    assert "num_nodes" not in job
    assert "removed" in job["next_steps"][0]
    # An explicit filter uses the same cached client and must still fail.
    result = discovery.list_training_jobs(runtime="removed", namespace="team-a")
    assert result["error_code"] == "RESOURCE_NOT_FOUND"
    backend.custom_api.list_namespaced_custom_object.assert_not_called()


@pytest.mark.parametrize("cursor", [None, 0])
def test_retained_pod_logs(backend: KubernetesBackend, cursor: int | None) -> None:
    read = backend.core_api.read_namespaced_pod_log
    if cursor is None:
        read.return_value = "done"
    else:
        read.return_value.read.side_effect = [b"done\n", b""]
    result = monitoring.get_training_logs("history", namespace="team-a", since_line=cursor)
    assert result["data"]["logs"] == "done"
    assert read.call_args.kwargs["name"] == "history-node-0-xyz"
    assert read.call_args.kwargs["namespace"] == "team-a"


def test_events_and_wait_use_retained_job(backend: KubernetesBackend) -> None:
    event = SimpleNamespace(
        metadata={"name": "finished"},
        involved_object=SimpleNamespace(kind="Pod", name="history-node-0-xyz"),
        first_timestamp="2026-06-02T00:00:00Z",
        reason="Completed",
        message="Training completed",
    )
    backend.core_api.list_namespaced_event.return_value.get.return_value.items = [event]
    events = monitoring.get_training_events("history", namespace="team-a")["data"]["events"]
    assert [item["involved_object_name"] for item in events] == ["history-node-0-xyz"]
    assert monitoring.wait_for_training("history", namespace="team-a")["data"]["reached"]


@pytest.mark.parametrize("status,code", [(403, "PERMISSION_DENIED"), (500, "SDK_ERROR")])
def test_runtime_errors_propagate(backend: KubernetesBackend, status: int, code: str) -> None:
    backend.custom_api.get_cluster_custom_object.side_effect = ApiException(status=status)
    assert discovery.get_training_job("history", namespace="team-a")["error_code"] == code
    assert discovery.list_training_jobs(namespace="team-a")["error_code"] == code
    backend.core_api.list_namespaced_pod.assert_not_called()


def test_missing_job_still_returns_not_found(backend: KubernetesBackend) -> None:
    result = discovery.get_training_job("absent", namespace="team-a")
    assert result["error_code"] == "RESOURCE_NOT_FOUND"
    backend.custom_api.get_cluster_custom_object.assert_not_called()


def _add_launcher(backend: KubernetesBackend) -> None:
    pods = backend.core_api.list_namespaced_pod.return_value
    items = pods.get.return_value.to_dict.return_value["items"]
    launcher = deepcopy(items[0])
    launcher["metadata"]["name"] = "history-launcher-0-xyz"
    launcher["metadata"]["labels"][constants.JOBSET_RJOB_NAME_LABEL] = constants.LAUNCHER
    items.append(launcher)
    pods.items = [launcher]


@pytest.mark.parametrize("cursor", [None, 0])
def test_mpi_launcher_and_worker_keep_distinct_indices(
    backend: KubernetesBackend, cursor: int | None
) -> None:
    _add_launcher(backend)
    steps = discovery.get_training_job("history", namespace="team-a")["data"]["steps"]
    assert [step["name"] for step in steps] == ["node-0", "node-1"]
    assert backend.core_api.list_namespaced_pod.call_args_list[0] == call(
        namespace="team-a",
        label_selector=(
            f"{constants.JOBSET_NAME_LABEL}=history,{constants.JOBSET_RJOB_NAME_LABEL}=launcher"
        ),
        limit=1,
        _request_timeout=K8S_TIMEOUT,
    )
    read = backend.core_api.read_namespaced_pod_log
    for step, pod in [("node-0", "history-launcher-0-xyz"), ("node-1", "history-node-0-xyz")]:
        if cursor is None:
            read.return_value = "done"
        else:
            read.return_value.read.side_effect = [b"done", b""]
        result = monitoring.get_training_logs(
            "history", step=step, namespace="team-a", since_line=cursor
        )
        assert result["data"]["logs"] == "done"
        assert read.call_args.kwargs["name"] == pod


def _add_mpi_workers(backend: KubernetesBackend) -> None:
    _add_launcher(backend)
    pods = backend.core_api.list_namespaced_pod.return_value
    items = pods.get.return_value.to_dict.return_value["items"]
    worker = deepcopy(items[0])
    worker["metadata"]["name"] = "history-node-1-xyz"
    worker["metadata"]["labels"][constants.JOB_INDEX_LABEL] = "1"
    items.append(worker)


@pytest.mark.parametrize(
    ("step", "expected_pod"),
    [
        ("node-0", "history-launcher-0-xyz"),
        ("node-1", "history-node-0-xyz"),
        ("node-2", "history-node-1-xyz"),
    ],
)
@pytest.mark.parametrize("cursor", [None, 0])
def test_mpi_previous_logs_use_the_active_pod(
    backend: KubernetesBackend, step: str, expected_pod: str, cursor: int | None
) -> None:
    _add_mpi_workers(backend)
    pods = backend.core_api.list_namespaced_pod.return_value
    items = pods.get.return_value.to_dict.return_value["items"]

    def list_pods(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("async_req") or kwargs.get("limit"):
            return pods
        return SimpleNamespace(
            items=[SimpleNamespace(metadata=SimpleNamespace(**pod["metadata"])) for pod in items]
        )

    def logs(*, name: str, previous: bool = False, **kwargs: Any) -> Any:
        text = f"crash on {name}" if previous else ""
        if kwargs.get("_preload_content") is False:
            return MagicMock(read=MagicMock(side_effect=[text.encode(), b""]))
        return text

    backend.core_api.list_namespaced_pod.side_effect = list_pods
    read = backend.core_api.read_namespaced_pod_log
    read.side_effect = logs
    result = monitoring.get_training_logs(
        "history", step=step, namespace="team-a", since_line=cursor
    )
    assert [(c.kwargs["name"], c.kwargs.get("previous", False)) for c in read.call_args_list] == [
        (expected_pod, False),
        (expected_pod, True),
    ]
    if cursor is None:
        assert result["data"]["logs"] == f"crash on {expected_pod}"
    else:
        assert result["error_code"] == "VALIDATION_ERROR"
    assert backend.custom_api.get_cluster_custom_object.call_count == 1


def test_missing_mpi_worker_does_not_redirect_logs(backend: KubernetesBackend) -> None:
    _add_mpi_workers(backend)
    pods = backend.core_api.list_namespaced_pod.return_value
    del pods.get.return_value.to_dict.return_value["items"][0]

    result = monitoring.get_training_logs("history", step="node-1", namespace="team-a")
    assert "node-2" in result["data"]["next_steps"][0]
    backend.core_api.read_namespaced_pod_log.assert_not_called()


@pytest.mark.parametrize("status", [403, 404, 500])
def test_unavailable_mpi_pod_does_not_redirect_previous_logs(
    backend: KubernetesBackend, status: int
) -> None:
    _add_mpi_workers(backend)
    read = backend.core_api.read_namespaced_pod_log
    read.side_effect = ["", ApiException(status=status), "another worker's logs"]
    result = monitoring.get_training_logs("history", step="node-1", namespace="team-a")
    data = result["data"]
    assert data["logs"] == ""
    assert "history-node-0-xyz" in data["next_steps"][0]
    assert [c.kwargs["name"] for c in read.call_args_list] == ["history-node-0-xyz"] * 2

    # The next request must hydrate the steps again on the cached namespace client.
    pods = backend.core_api.list_namespaced_pod.return_value
    pods.get.return_value.to_dict.return_value["items"][0]["metadata"]["name"] = "replacement"
    read.side_effect = ["new output"]
    fresh = monitoring.get_training_logs("history", step="node-1", namespace="team-a")
    assert fresh["data"]["logs"] == "new output"
    assert read.call_args.kwargs["name"] == "replacement"


@pytest.mark.parametrize("step", ["node-0", "node-1"])
def test_cursor_cannot_move_to_another_pod_after_launcher_cleanup(
    backend: KubernetesBackend, step: str
) -> None:
    _add_mpi_workers(backend)
    pods = backend.core_api.list_namespaced_pod.return_value
    items = pods.get.return_value.to_dict.return_value["items"]
    read = backend.core_api.read_namespaced_pod_log

    def page(offset: int) -> dict[str, Any]:
        read.return_value.read.side_effect = [b"first\nsecond\nthird\n", b""]
        return monitoring.get_training_logs(
            "history", namespace="team-a", step=step, since_line=offset, max_lines=1
        )

    first = page(0)["data"]
    source = read.call_args.kwargs["name"]
    second = page(first["next_offset"])["data"]
    assert second["logs"] == "second"
    assert read.call_args.kwargs["name"] == source

    # Both workers still have enough lines to silently accept the old offset.
    items.remove(pods.items[0])
    pods.items = []
    read.reset_mock()
    result = page(second["next_offset"])
    assert result["error_code"] == "VALIDATION_ERROR"
    assert "launcher" in result["error"]
    assert "get_training_job" in result["hint"]
    read.assert_not_called()

    assert page(0)["data"]["logs"] == "first"
    assert read.call_args.kwargs["name"] != source


def test_initializer_cursor_does_not_depend_on_node_numbering(backend: KubernetesBackend) -> None:
    pods = backend.core_api.list_namespaced_pod.return_value
    pod = pods.get.return_value.to_dict.return_value["items"][0]
    step = constants.MODEL_INITIALIZER
    pod["metadata"]["name"] = "history-model-initializer-xyz"
    pod["metadata"]["labels"][constants.JOBSET_RJOB_NAME_LABEL] = step
    pod["spec"]["containers"][0]["name"] = step
    read = backend.core_api.read_namespaced_pod_log
    read.return_value.read.side_effect = [b"first\nsecond\n", b""]

    result = monitoring.get_training_logs("history", step=step, namespace="team-a", since_line=1)
    assert result["data"]["logs"] == "second"
    assert read.call_args.kwargs["name"] == pod["metadata"]["name"]
