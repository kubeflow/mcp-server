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

"""Submitting a TrainJob when the API server's reply to the create is lost.

The tools run against the real Kubeflow SDK backend with an in-memory API server behind
it, so these tests also fail if the SDK changes the errors or options they depend on.
"""

import multiprocessing
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
from kubernetes.client.exceptions import ApiException
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from kubeflow_mcp.common.utils import MCP_CREATION_LABEL, MCP_MANAGED_LABEL
from kubeflow_mcp.conftest import verify_tool_error, verify_tool_success
from kubeflow_mcp.trainer.api import training
from kubeflow_mcp.trainer.api.training import (
    fine_tune,
    run_container_training,
    run_custom_training,
)

TOOLS = [
    pytest.param(
        fine_tune,
        {"model": "hf://org/model", "dataset": "hf://org/ds", "runtime": "torchtune"},
        id="fine_tune",
    ),
    pytest.param(
        run_custom_training, {"script": "print('hello')", "runtime": "torch"}, id="custom"
    ),
    pytest.param(run_container_training, {"image": "org/image:1", "runtime": "torch"}, id="image"),
]

# Failures after which the job may or may not exist.
UNCONFIRMED = [
    pytest.param(ProtocolError("Connection aborted."), id="dropped-connection"),
    pytest.param(ReadTimeoutError(MagicMock(), "/", "Read timed out."), id="read-timeout"),
    pytest.param(multiprocessing.TimeoutError(), id="sdk-timeout"),
    pytest.param(ApiException(status=500, reason="etcdserver: request timed out"), id="500"),
    pytest.param(ApiException(status=504, reason="Gateway Timeout"), id="504"),
]


def _raiser(error: Exception) -> Callable[..., None]:
    def _raise(*_args: Any) -> None:
        raise error

    return _raise


class FakeCluster:
    """The part of CustomObjectsApi that a submission uses, backed by a dict."""

    def __init__(self) -> None:
        self.jobs: dict[tuple[str, str], dict[str, Any]] = {}
        self.creates: list[str] = []
        self.lookups = 0
        # Run for each create, before and after the job is stored.
        self.before_store: Callable[[], None] = lambda: None
        self.after_store: Callable[[], None] = lambda: None
        self.on_lookup: Callable[[int], None] = lambda _count: None

    def create_namespaced_custom_object(
        self, _group: str, _version: str, namespace: str, _plural: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        name = body["metadata"]["name"]
        self.creates.append(name)
        self.before_store()
        if (namespace, name) in self.jobs:
            raise ApiException(status=409, reason="Conflict")
        self.jobs[(namespace, name)] = body
        self.after_store()
        return body

    def get_namespaced_custom_object(
        self,
        group: str,
        version: str,
        namespace: str,
        plural: str,
        name: str,
        async_req: bool = False,
        **_kwargs: Any,
    ) -> Any:
        if plural == "trainjobs":
            self.lookups += 1
            self.on_lookup(self.lookups)
            if (namespace, name) not in self.jobs:
                raise ApiException(status=404, reason="Not Found")
            return self.jobs[(namespace, name)]

        # Only cluster-scoped runtimes exist here. The SDK reads runtimes asynchronously.
        not_found = ApiException(status=404, reason="Not Found")
        if async_req:
            return SimpleNamespace(get=_raiser(not_found))
        raise not_found

    def get_cluster_custom_object(
        self, group: str, version: str, plural: str, name: str, async_req: bool = False, **_: Any
    ) -> Any:
        workspace = {"name": "workspace", "mountPath": "/workspace"}
        containers = [{"name": "node", "image": "org/runtime:1", "volumeMounts": [workspace]}]
        runtime = {
            "kind": "ClusterTrainingRuntime",
            "metadata": {"name": name, "labels": {"trainer.kubeflow.org/framework": name}},
            "spec": {
                "mlPolicy": {"numNodes": 1, "torch": {}},
                "template": {
                    "spec": {
                        "replicatedJobs": [
                            {
                                "name": "node",
                                "template": {
                                    "metadata": {
                                        "labels": {
                                            "trainer.kubeflow.org/trainjob-ancestor-step": "trainer"
                                        }
                                    },
                                    "spec": {"template": {"spec": {"containers": containers}}},
                                },
                            }
                        ]
                    }
                },
            },
        }
        return SimpleNamespace(get=lambda _timeout: runtime) if async_req else runtime


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> FakeCluster:
    fake = FakeCluster()

    def client_for(namespace: str | None = None) -> Any:
        backend = KubernetesBackend.__new__(KubernetesBackend)
        backend.custom_api = fake
        backend.namespace = namespace or "team-default"
        return SimpleNamespace(train=backend.train, backend=backend)

    monkeypatch.setattr(training, "_get_client", client_for)
    monkeypatch.setattr(training, "check_namespace_allowed", lambda _namespace: None)
    monkeypatch.setattr(training, "_check_gpu_available", lambda *_a, **_k: None)
    monkeypatch.setattr(training, "_check_hf_repos_exist", lambda *_a: None)
    monkeypatch.setattr("kubeflow_mcp.common.utils.get_trainer_client", client_for)
    monkeypatch.setattr("kubeflow_mcp.common.utils.get_custom_objects_api", lambda: fake)
    monkeypatch.setattr(training.time, "sleep", lambda _seconds: None)
    return fake


@pytest.mark.parametrize("error", UNCONFIRMED)
@pytest.mark.parametrize(("tool", "config"), TOOLS)
def test_job_created_despite_a_lost_reply_is_reported_as_submitted(
    cluster: FakeCluster,
    tool: Callable[..., dict[str, Any]],
    config: dict[str, Any],
    error: Exception,
) -> None:
    cluster.after_store = _raiser(error)

    data = verify_tool_success(tool(**config, confirmed=True))

    assert list(cluster.jobs) == [("team-default", data["job_name"])]
    assert cluster.creates == [data["job_name"]]
    assert "Do not submit it again" in data["warning"]
    assert data["job_name"] in data["message"]
    assert data["next_steps"]


@pytest.mark.parametrize("error", UNCONFIRMED)
@pytest.mark.parametrize(("tool", "config"), TOOLS)
def test_job_that_was_not_created_keeps_the_error_and_names_the_retry(
    cluster: FakeCluster,
    tool: Callable[..., dict[str, Any]],
    config: dict[str, Any],
    error: Exception,
) -> None:
    cluster.before_store = _raiser(error)

    result = verify_tool_error(tool(**config, confirmed=True), error_code="SDK_ERROR")

    assert not cluster.jobs
    assert len(cluster.creates) == 1, "the create must never be repeated by the server"
    assert result["error"].endswith(f"TrainJob: team-default/{cluster.creates[0]}")
    assert result["details"] == {"cause": str(error)}
    assert "most likely not created" in result["hint"]
    assert f"pass name='{cluster.creates[0]}'" in result["hint"]


@pytest.mark.parametrize(("tool", "config"), TOOLS)
def test_confirmed_submission_is_not_looked_up(
    cluster: FakeCluster, tool: Callable[..., dict[str, Any]], config: dict[str, Any]
) -> None:
    data = verify_tool_success(tool(**config, confirmed=True))

    assert "warning" not in data
    assert cluster.lookups == 0


@pytest.mark.parametrize("lookup_status", [403, 500])
def test_retry_with_the_suggested_name_cannot_start_a_second_job(
    cluster: FakeCluster, lookup_status: int
) -> None:
    """The job exists, but neither the reply nor the lookups get through."""
    cluster.after_store = _raiser(ProtocolError("Connection aborted."))
    cluster.on_lookup = _raiser(ApiException(status=lookup_status))

    first = verify_tool_error(
        run_container_training(image="org/image:1", namespace="team-a", confirmed=True),
        error_code="SDK_ERROR",
    )
    name = cluster.creates[0]
    assert "may be running" in first["hint"]
    assert f"get_training_job(name='{name}', namespace='team-a')" in first["hint"]
    assert f"pass name='{name}', namespace='team-a'," in first["hint"]

    retry = run_container_training(
        image="org/image:1", name=name, namespace="team-a", confirmed=True
    )
    verify_tool_error(retry)
    assert list(cluster.jobs) == [("team-a", name)]


def test_guidance_keeps_an_explicit_namespace(cluster: FakeCluster) -> None:
    """The same name in the default namespace would not clash with the first job."""
    lost = ProtocolError("Connection aborted.")

    cluster.before_store = _raiser(lost)
    result = verify_tool_error(
        run_container_training(image="org/image:1", namespace="team-a", confirmed=True)
    )
    assert "most likely not created" in result["hint"]
    assert f"pass name='{cluster.creates[0]}', namespace='team-a'," in result["hint"]

    cluster.before_store, cluster.after_store = lambda: None, _raiser(lost)
    data = verify_tool_success(
        run_container_training(image="org/image:1", namespace="team-a", confirmed=True)
    )
    assert "found in namespace 'team-a'" in data["warning"]


def test_job_that_shows_up_late_is_found(cluster: FakeCluster) -> None:
    """The first lookup fails with the connection, the second one gets through."""

    def fail_once(count: int) -> None:
        if count == 1:
            raise ProtocolError("Connection aborted.")

    cluster.after_store = _raiser(ProtocolError("Connection aborted."))
    cluster.on_lookup = fail_once

    data = verify_tool_success(run_container_training(image="org/image:1", confirmed=True))

    assert data["warning"]
    assert cluster.lookups == 2


@pytest.mark.parametrize("labels", [{}, {MCP_CREATION_LABEL: "someone-else"}, None])
def test_job_of_another_caller_is_not_reported_as_ours(
    cluster: FakeCluster, labels: dict[str, str] | None
) -> None:
    cluster.jobs[("team-default", "shared")] = {"metadata": {"name": "shared", "labels": labels}}
    cluster.before_store = _raiser(ApiException(status=504, reason="Gateway Timeout"))

    result = verify_tool_error(
        run_container_training(image="org/image:1", name="shared", confirmed=True)
    )

    assert "this call did not create it" in result["hint"]
    # It may be the job of an earlier attempt, so the hint must not just say to rename.
    assert "earlier attempt" in result["hint"]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422, 429])
def test_refused_create_is_not_looked_up(cluster: FakeCluster, status: int) -> None:
    cluster.before_store = _raiser(ApiException(status=status))

    result = verify_tool_error(run_container_training(image="org/image:1", confirmed=True))

    assert cluster.lookups == 0
    assert "did not confirm" not in result["hint"]


def test_failure_before_the_create_is_not_looked_up(
    cluster: FakeCluster, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing was sent, even though the runtime has the same name as the job."""
    unreachable = MagicMock(side_effect=ProtocolError("Connection aborted."))
    monkeypatch.setattr(cluster, "get_cluster_custom_object", unreachable)
    monkeypatch.setattr(cluster, "get_namespaced_custom_object", unreachable)

    result = verify_tool_error(
        run_container_training(image="org/image:1", name="torch", runtime="torch", confirmed=True)
    )

    assert not cluster.creates
    assert result["hint"] == "Read trainer://guides/troubleshooting"


def test_user_name_and_labels_are_kept(cluster: FakeCluster) -> None:
    labels = {"team": "nlp"}

    data = verify_tool_success(
        run_container_training(image="org/image:1", name="my-job", labels=labels, confirmed=True)
    )

    assert data["job_name"] == "my-job"
    created = cluster.jobs[("team-default", "my-job")]["metadata"]["labels"]
    assert created["team"] == "nlp"
    assert created[MCP_MANAGED_LABEL] == "mcp"
    assert created[MCP_CREATION_LABEL]
    assert labels == {"team": "nlp"}, "the caller's labels must not be modified"


def test_every_submission_gets_its_own_name_and_creation_id(cluster: FakeCluster) -> None:
    for _ in range(2):
        verify_tool_success(run_container_training(image="org/image:1", confirmed=True))

    ids = {job["metadata"]["labels"][MCP_CREATION_LABEL] for job in cluster.jobs.values()}
    assert len(cluster.jobs) == len(ids) == 2
