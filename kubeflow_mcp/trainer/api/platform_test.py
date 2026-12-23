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

"""Tests for trainer/api/platform.py — CRD inspection and runtime CRUD."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from kubeflow.trainer.constants import constants as trainer_constants
from kubernetes.client.exceptions import ApiException
from tests.common import (
    CONFIG_ERROR,
    FAILED,
    KUBERNETES_ERROR,
    PERMISSION_DENIED,
    RESOURCE_NOT_FOUND,
    SUCCESS,
    VALIDATION_ERROR,
    TestCase,
    assert_test_case,
)

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import is_infrastructure_error, record_tool_result
from kubeflow_mcp.conftest import create_mock_trainjob, verify_tool_error, verify_tool_success
from kubeflow_mcp.core.policy import get_allowed_tools
from kubeflow_mcp.core.resilience import CircuitBreaker, CircuitState
from kubeflow_mcp.trainer.api.platform import (
    ControllerNamespaceConfigError,
    _find_controller_pod,
    create_runtime,
    delete_runtime,
    inspect_controller,
    inspect_crd,
    patch_runtime,
)

# ─── Validation ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="rejects invalid top-level patch keys",
            expected_status=FAILED,
            config={
                "name": "torchtune-llama",
                "patch": {"status": {"phase": "Ready"}},
                "confirmed": False,
            },
            expected_error_code=VALIDATION_ERROR,
        ),
        TestCase(
            name="preview accepts valid patch keys",
            expected_status=SUCCESS,
            config={
                "name": "torchtune-llama",
                "patch": {"spec": {"template": {}}},
                "confirmed": False,
            },
        ),
    ],
)
def test_patch_runtime_validation(test_case):
    assert_test_case(test_case, patch_runtime)


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="rejects invalid top-level spec keys",
            expected_status=FAILED,
            config={
                "name": "torchtune-llama",
                "spec": {"replicas": 1},
                "confirmed": False,
            },
            expected_error_code=VALIDATION_ERROR,
        ),
        TestCase(
            name="preview accepts valid spec keys",
            expected_status=SUCCESS,
            config={
                "name": "torchtune-llama",
                "spec": {"template": {"spec": {"numNodes": 1}}},
                "confirmed": False,
            },
        ),
    ],
)
def test_create_runtime_validation(test_case):
    assert_test_case(test_case, create_runtime)


_BAD_RUNTIME_NAMES = [
    "",
    "   ",
    "UPPER-Case",
    "bad_underscore",
    "name with space",
    "../escape",
    "name/slash",
    "-leading",
    "trailing-",
    "a" * 300,
]


@pytest.mark.parametrize("bad_name", _BAD_RUNTIME_NAMES)
def test_runtime_tools_reject_invalid_names_before_api_call(bad_name, mock_k8s_apis):
    """Runtime CRUD must validate names like every other trainer module.

    The K8s API would reject most of these too, but the tools reported success
    and issued the call, which is inconsistent with discovery/monitoring and
    lets an empty name reach a cluster-scoped delete.
    """
    api = mock_k8s_apis["custom"]

    for result in (
        delete_runtime(bad_name, confirmed=True),
        patch_runtime(bad_name, patch={"spec": {"template": {}}}, confirmed=True),
        create_runtime(bad_name, spec={"template": {}}, confirmed=True),
    ):
        verify_tool_error(result, error_code=VALIDATION_ERROR)

    assert not api.delete_cluster_custom_object.called
    assert not api.patch_cluster_custom_object.called
    assert not api.create_cluster_custom_object.called


@pytest.mark.parametrize("bad_namespace", ["my namespace", "INVALID_NS", "namespace/name"])
def test_inspect_controller_rejects_invalid_namespace_before_api_call(bad_namespace, monkeypatch):
    core_api_requested = False

    def fail_if_core_api_requested():
        nonlocal core_api_requested
        core_api_requested = True
        raise AssertionError("Kubernetes API must not be initialized for invalid namespace")

    monkeypatch.setattr(mcp_utils, "get_core_v1_api", fail_if_core_api_requested)
    result = inspect_controller(namespace=bad_namespace)

    verify_tool_error(result, error_code=VALIDATION_ERROR)
    assert not core_api_requested


@pytest.mark.parametrize(
    "good_name",
    ["torchtune-llama3.2-1b", "torchtune-qwen2.5-1.5b", "torch-distributed", "r1"],
)
def test_runtime_tools_accept_dotted_runtime_names(good_name, mock_k8s_apis):
    """Runtime names are K8s object names, so the torchtune runtimes Trainer
    ships (which contain dots) must keep working."""
    result = delete_runtime(good_name, confirmed=False)

    data = verify_tool_success(result)
    assert data["runtime"] == good_name


# ─── Runtime CRUD ───────────────────────────────────────────────────────────


def test_patch_runtime_confirmed_applies_merge_patch(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.patch_cluster_custom_object.return_value = {
        "metadata": {"resourceVersion": "123"},
    }
    patch_body = {"spec": {"template": {"spec": {"numNodes": 2}}}}

    result = patch_runtime("torchtune-llama", patch=patch_body, confirmed=True)

    data = verify_tool_success(result)
    assert data["runtime"] == "torchtune-llama"
    assert data["patched"] is True
    assert data["resource_version"] == "123"
    api.patch_cluster_custom_object.assert_called_once_with(
        group=trainer_constants.GROUP,
        version=trainer_constants.VERSION,
        plural="clustertrainingruntimes",
        name="torchtune-llama",
        body=patch_body,
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


def _runtime_with_jobs() -> dict:
    node = {"name": "node", "image": "old", "command": ["tune", "run"], "args": ["a"]}
    init = {"name": "dataset-initializer", "image": "init"}
    return {
        "spec": {
            "template": {
                "spec": {
                    "replicatedJobs": [
                        {"name": "dataset-initializer", "containers": [init]},
                        {"name": "node", "containers": [node]},
                    ]
                }
            }
        }
    }


def _patch_jobs(jobs: list[dict]) -> dict:
    return {"spec": {"template": {"spec": {"replicatedJobs": jobs}}}}


def _sent_jobs(api) -> list[dict]:
    body = api.patch_cluster_custom_object.call_args.kwargs["body"]
    return body["spec"]["template"]["spec"]["replicatedJobs"]


def test_patch_runtime_keeps_unmentioned_entries_of_named_lists(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.get_cluster_custom_object.return_value = _runtime_with_jobs()
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = _patch_jobs([{"name": "node", "containers": [{"name": "node", "image": "new"}]}])

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    jobs = _sent_jobs(api)
    assert [j["name"] for j in jobs] == ["dataset-initializer", "node"]
    assert jobs[1]["containers"] == [
        {"name": "node", "image": "new", "command": ["tune", "run"], "args": ["a"]}
    ]


def test_patch_runtime_applies_requested_order_when_all_entries_listed(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.get_cluster_custom_object.return_value = _runtime_with_jobs()
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = _patch_jobs([{"name": "node"}, {"name": "dataset-initializer"}])

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    jobs = _sent_jobs(api)
    assert [j["name"] for j in jobs] == ["node", "dataset-initializer"]
    assert jobs[0]["containers"][0]["command"] == ["tune", "run"]


def test_patch_runtime_preview_states_merge_semantics():
    result = patch_runtime("torchtune-llama", patch={"spec": {"x": 1}})
    assert "cannot remove" in result["data"]["merge_semantics"]
    assert "clears all entries" in result["data"]["merge_semantics"]


def test_patch_runtime_appends_new_entry_and_honours_null(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.get_cluster_custom_object.return_value = _runtime_with_jobs()
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = _patch_jobs(
        [
            {"name": "node", "containers": [{"name": "node", "args": None}]},
            {"name": "extra", "containers": []},
        ]
    )

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    jobs = _sent_jobs(api)
    assert [j["name"] for j in jobs] == ["dataset-initializer", "node", "extra"]
    assert "args" not in jobs[1]["containers"][0]
    assert jobs[1]["containers"][0]["command"] == ["tune", "run"]


def test_patch_runtime_still_replaces_unnamed_and_empty_lists(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.get_cluster_custom_object.return_value = _runtime_with_jobs()
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = {"spec": {"template": {"spec": {"replicatedJobs": [], "tags": ["a", "b"]}}}}

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    assert api.patch_cluster_custom_object.call_args.kwargs["body"] == patch_body


def test_patch_runtime_replaces_named_lists_under_unsupported_keys(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    current = _runtime_with_jobs()
    current["spec"]["other"] = [{"name": "a"}, {"name": "b"}]
    api.get_cluster_custom_object.return_value = current
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = {"spec": {"other": [{"name": "a", "x": 1}]}}

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    assert api.patch_cluster_custom_object.call_args.kwargs["body"] == patch_body


def test_patch_runtime_pins_resource_version_and_reports_conflict(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    current = _runtime_with_jobs()
    current["metadata"] = {"resourceVersion": "7"}
    api.get_cluster_custom_object.return_value = current
    api.patch_cluster_custom_object.side_effect = ApiException(status=409, reason="Conflict")

    result = patch_runtime(
        "torchtune-llama", patch={"metadata": {"labels": {"a": "b"}}}, confirmed=True
    )

    body = api.patch_cluster_custom_object.call_args.kwargs["body"]
    assert body["metadata"] == {"labels": {"a": "b"}, "resourceVersion": "7"}
    error = verify_tool_error(result, error_code=KUBERNETES_ERROR)
    assert "changed while patching" in error["error"]


def test_patch_runtime_merges_volume_mounts_by_mount_path(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    current = _runtime_with_jobs()
    current["spec"]["template"]["spec"]["replicatedJobs"][1]["containers"][0]["volumeMounts"] = [
        {"name": "data", "mountPath": "/data/train"}
    ]
    api.get_cluster_custom_object.return_value = current
    api.patch_cluster_custom_object.return_value = {"metadata": {}}
    patch_body = _patch_jobs(
        [
            {
                "name": "node",
                "containers": [
                    {"name": "node", "volumeMounts": [{"name": "data", "mountPath": "/data/eval"}]}
                ],
            }
        ]
    )

    verify_tool_success(patch_runtime("torchtune-llama", patch=patch_body, confirmed=True))

    mounts = _sent_jobs(api)[1]["containers"][0]["volumeMounts"]
    assert [m["mountPath"] for m in mounts] == ["/data/train", "/data/eval"]


def test_patch_runtime_keeps_caller_resource_version(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    current = _runtime_with_jobs()
    current["metadata"] = {"resourceVersion": "7"}
    api.get_cluster_custom_object.return_value = current
    api.patch_cluster_custom_object.return_value = {"metadata": {}}

    verify_tool_success(
        patch_runtime(
            "torchtune-llama", patch={"metadata": {"resourceVersion": "5"}}, confirmed=True
        )
    )

    body = api.patch_cluster_custom_object.call_args.kwargs["body"]
    assert body["metadata"]["resourceVersion"] == "5"


def test_patch_runtime_missing_runtime_is_not_patched(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.get_cluster_custom_object.side_effect = ApiException(status=404, reason="Not Found")

    result = patch_runtime(
        "missing-runtime", patch={"spec": {"labels": {"a": "b"}}}, confirmed=True
    )

    verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)
    api.patch_cluster_custom_object.assert_not_called()


def test_patch_runtime_invalid_runtime_name_returns_not_found(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.patch_cluster_custom_object.side_effect = ApiException(status=404, reason="Not Found")

    result = patch_runtime(
        "missing-runtime",
        patch={"spec": {"labels": {"env": "test"}}},
        confirmed=True,
    )

    error = verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)
    assert "missing-runtime" in error["error"]


def test_create_runtime_confirmed_creates_runtime(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.create_cluster_custom_object.return_value = {
        "metadata": {"resourceVersion": "9"},
    }
    spec = {"template": {"spec": {"numNodes": 1}}}

    result = create_runtime("new-runtime", spec=spec, confirmed=True)

    data = verify_tool_success(result)
    assert data["runtime"] == "new-runtime"
    assert data["created"] is True
    assert data["resource_version"] == "9"
    api.create_cluster_custom_object.assert_called_once_with(
        group=trainer_constants.GROUP,
        version=trainer_constants.VERSION,
        plural="clustertrainingruntimes",
        body={
            "apiVersion": f"{trainer_constants.GROUP}/{trainer_constants.VERSION}",
            "kind": "ClusterTrainingRuntime",
            "metadata": {"name": "new-runtime"},
            "spec": spec,
        },
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


def test_create_runtime_name_collision_returns_kubernetes_error(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    collision = ApiException(status=409, reason="Already Exists")
    api.create_cluster_custom_object.side_effect = collision

    result = create_runtime(
        "existing-runtime",
        spec={"labels": {"team": "ml"}},
        confirmed=True,
    )

    error = verify_tool_error(result, error_code=KUBERNETES_ERROR)
    assert error["details"]["message"] == str(collision)


def test_delete_runtime_preview_lists_dependent_trainjobs(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.list_cluster_custom_object.return_value = {
        "items": [
            create_mock_trainjob(name="job-a", namespace="ml"),
            create_mock_trainjob(name="job-b", namespace="ml"),
        ],
    }

    result = delete_runtime("torchtune-llama", confirmed=False)

    data = verify_tool_success(result)
    assert data["dependent_count"] == 2
    assert data["dependent_jobs"] == [
        {"name": "job-a", "namespace": "ml"},
        {"name": "job-b", "namespace": "ml"},
    ]
    assert "2 TrainJob(s)" in data["warning"]
    assert data["dependents_checked"] is True
    api.delete_cluster_custom_object.assert_not_called()


def test_delete_runtime_preview_reports_failed_dependency_check(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.list_cluster_custom_object.side_effect = ApiException(status=403, reason="Forbidden")

    result = delete_runtime("torchtune-llama", confirmed=False)

    data = verify_tool_success(result)
    assert data["dependents_checked"] is False
    assert data["dependent_count"] == 0
    assert data["warning"].startswith("Could not check which TrainJobs use this runtime")
    assert data["message"].startswith("A confirmed delete is refused")
    assert data["dependency_check_error"]["exception"] == "ApiException"
    api.delete_cluster_custom_object.assert_not_called()


@pytest.mark.parametrize(
    ("list_error", "error_code"),
    [
        (ApiException(status=403, reason="Forbidden"), PERMISSION_DENIED),
        (ApiException(status=500, reason="Internal Server Error"), KUBERNETES_ERROR),
    ],
)
def test_delete_runtime_confirmed_refuses_when_check_fails(mock_k8s_apis, list_error, error_code):
    api = mock_k8s_apis["custom"]
    api.list_cluster_custom_object.side_effect = list_error

    result = delete_runtime("torchtune-llama", confirmed=True)

    verify_tool_error(result, error_code=error_code)
    assert result["error"].startswith("Did not delete ClusterTrainingRuntime 'torchtune-llama'")
    assert result["details"]["exception"] == "ApiException"
    assert ("hint" in result["details"]) is (error_code == PERMISSION_DENIED)
    api.delete_cluster_custom_object.assert_not_called()


@pytest.mark.parametrize(
    ("runtime_ref", "counted"),
    [
        ({"name": "torchtune-llama"}, True),
        ({"name": "torchtune-llama", "kind": "ClusterTrainingRuntime"}, True),
        (
            {
                "name": "torchtune-llama",
                "kind": "ClusterTrainingRuntime",
                "apiGroup": trainer_constants.GROUP,
            },
            True,
        ),
        ({"name": "torchtune-llama", "kind": "TrainingRuntime"}, False),
        ({"name": "torchtune-llama", "apiGroup": "example.com"}, False),
        ({"name": "other-runtime"}, False),
        (None, False),
    ],
)
def test_delete_runtime_counts_only_jobs_on_the_cluster_runtime(
    mock_k8s_apis, runtime_ref, counted
):
    job = create_mock_trainjob(name="job-a", namespace="ml")
    job["spec"]["runtimeRef"] = runtime_ref
    api = mock_k8s_apis["custom"]
    api.list_cluster_custom_object.return_value = {"items": [job]}

    result = delete_runtime("torchtune-llama", confirmed=False)

    data = verify_tool_success(result)
    assert data["dependents_checked"] is True
    assert data["dependent_count"] == (1 if counted else 0)


def test_delete_runtime_confirmed_removes_runtime(mock_k8s_apis):
    api = mock_k8s_apis["custom"]
    api.list_cluster_custom_object.return_value = {
        "items": [create_mock_trainjob(name="job-a", namespace="ml")],
    }

    result = delete_runtime("torchtune-llama", confirmed=True)

    data = verify_tool_success(result)
    assert data["runtime"] == "torchtune-llama"
    assert data["deleted"] is True
    assert data["dependent_jobs_affected"] == 1
    api.delete_cluster_custom_object.assert_called_once_with(
        group=trainer_constants.GROUP,
        version=trainer_constants.VERSION,
        plural="clustertrainingruntimes",
        name="torchtune-llama",
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


def test_non_admin_persona_cannot_manage_runtimes():
    allowed_tools = get_allowed_tools("ml-engineer")

    assert allowed_tools is not None
    assert "patch_runtime" not in allowed_tools
    assert "create_runtime" not in allowed_tools
    assert "delete_runtime" not in allowed_tools


# ─── inspect_crd ─────────────────────────────────────────────────────────────


def test_inspect_crd_not_found(mock_k8s_apis):
    api = mock_k8s_apis["apiextensions"]
    api.read_custom_resource_definition.side_effect = ApiException(status=404, reason="Not Found")

    result = inspect_crd("missing.trainer.kubeflow.org")

    verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)


# ─── inspect_controller ─────────────────────────────────────────────────────


@pytest.fixture
def scan_default_namespaces(monkeypatch):
    monkeypatch.setattr("kubeflow_mcp.trainer.api.platform._get_controller_namespace", lambda: None)


@pytest.mark.parametrize(
    ("lookup_error", "error_code"),
    [
        (ApiException(status=403, reason="Forbidden"), PERMISSION_DENIED),
        (ApiException(status=500, reason="Internal Server Error"), KUBERNETES_ERROR),
        (ConnectionError("Connection refused"), KUBERNETES_ERROR),
    ],
)
def test_inspect_controller_reports_failed_lookup_instead_of_missing_pod(
    mock_k8s_apis, scan_default_namespaces, lookup_error, error_code
):
    mock_k8s_apis["core_v1"].list_namespaced_pod.side_effect = lookup_error

    result = inspect_controller()

    error = verify_tool_error(result, error_code=error_code)
    assert "No controller pod found" not in error["error"]


def test_inspect_controller_missing_pod_is_still_not_found(mock_k8s_apis, scan_default_namespaces):
    mock_k8s_apis["core_v1"].list_namespaced_pod.return_value = MagicMock(items=[])

    result = inspect_controller()

    verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)


@pytest.mark.parametrize("controller_name", ["trainer", "kubeflow-trainer"])
def test_inspect_controller_finds_pod_despite_forbidden_namespace(
    mock_k8s_apis, scan_default_namespaces, controller_name
):
    core = mock_k8s_apis["core_v1"]
    pod = MagicMock()
    pod.metadata.name = "trainer-controller-manager-0"
    pod.metadata.namespace = "kubeflow-system"
    pod.status.phase = "Running"

    def list_pods(namespace, label_selector, **_kwargs):
        if namespace == "kubeflow":
            raise ApiException(status=403, reason="Forbidden")
        selector = f"app.kubernetes.io/name={controller_name},app.kubernetes.io/component=manager"
        return MagicMock(items=[pod] if label_selector == selector else [])

    core.list_namespaced_pod.side_effect = list_pods
    core.read_namespaced_pod_log.return_value = "controller started"

    result = inspect_controller()

    data = verify_tool_success(result)
    assert data["pod"] == "trainer-controller-manager-0"
    assert data["namespace"] == "kubeflow-system"


def _controller_pod(namespace: str) -> MagicMock:
    pod = MagicMock()
    pod.metadata.name = "trainer-controller-manager-0"
    pod.metadata.namespace = namespace
    pod.status.phase = "Running"
    return pod


def test_inspect_controller_events_response(mock_k8s_apis, scan_default_namespaces):
    core = mock_k8s_apis["core_v1"]
    core.list_namespaced_pod.return_value = MagicMock(items=[_controller_pod("kubeflow-system")])
    event = MagicMock()
    event.type = "Warning"
    event.reason = "Failed"
    event.message = "Training job failed"
    event.count = 2
    event.first_timestamp = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    event.last_timestamp = None
    core.list_namespaced_event.return_value = MagicMock(items=[event])
    result = inspect_controller(view="events")
    data = verify_tool_success(result)
    assert data["pod"] == "trainer-controller-manager-0"
    assert data["namespace"] == "kubeflow-system"
    assert data["events"] == [
        {
            "type": "Warning",
            "reason": "Failed",
            "message": "Training job failed",
            "count": 2,
            "first_seen": "2024-01-02T03:04:05+00:00",
            "last_seen": None,
        }
    ]
    assert data["count"] == 1
    core.list_namespaced_event.assert_called_once_with(
        namespace="kubeflow-system",
        field_selector="involvedObject.name=trainer-controller-manager-0",
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


def test_inspect_controller_rejects_namespace_outside_policy(mock_k8s_apis, tmp_policy_file):
    tmp_policy_file({"policy": {"namespaces": ["team-a"]}})

    result = inspect_controller(namespace="team-b")

    verify_tool_error(result, error_code=PERMISSION_DENIED)
    assert not mock_k8s_apis["core_v1"].list_namespaced_pod.called


def test_inspect_controller_allows_namespace_in_policy(mock_k8s_apis, tmp_policy_file):
    tmp_policy_file({"policy": {"namespaces": ["kubeflow-system"]}})
    core = mock_k8s_apis["core_v1"]
    core.list_namespaced_pod.return_value = MagicMock(items=[_controller_pod("kubeflow-system")])
    core.read_namespaced_pod_log.return_value = "controller started"

    result = inspect_controller(namespace="kubeflow-system")

    assert verify_tool_success(result)["namespace"] == "kubeflow-system"


def test_inspect_controller_auto_discovery_is_exempt_from_policy(
    mock_k8s_apis, scan_default_namespaces, tmp_policy_file
):
    """Omitting namespace targets the admin-configured controller namespace, not the caller's."""
    tmp_policy_file({"policy": {"namespaces": ["team-a"]}})
    core = mock_k8s_apis["core_v1"]
    core.list_namespaced_pod.return_value = MagicMock(items=[_controller_pod("kubeflow")])
    core.read_namespaced_pod_log.return_value = "controller started"

    result = inspect_controller()

    assert verify_tool_success(result)["namespace"] == "kubeflow"


def test_inspect_crd_lists_only_trainer_crds(mock_k8s_apis):
    api = mock_k8s_apis["apiextensions"]

    trainer_crd = MagicMock()
    trainer_crd.metadata.name = "trainjobs.trainer.kubeflow.org"
    trainer_crd.spec.group = "trainer.kubeflow.org"
    trainer_crd.spec.scope = "Namespaced"

    version = MagicMock()
    version.name = "v1"
    version.served = True
    version.storage = True
    trainer_crd.spec.versions = [version]

    other_crd = MagicMock()
    other_crd.spec.group = "example.com"

    api.list_custom_resource_definition.return_value = MagicMock(items=[trainer_crd, other_crd])

    result = inspect_crd()

    data = verify_tool_success(result)
    assert data["count"] == 1
    assert data["crds"] == [
        {
            "name": "trainjobs.trainer.kubeflow.org",
            "group": "trainer.kubeflow.org",
            "versions": ["v1"],
            "scope": "Namespaced",
            "served_versions": ["v1"],
        }
    ]
    api.list_custom_resource_definition.assert_called_once_with(
        _request_timeout=mcp_utils.K8S_TIMEOUT
    )


def test_inspect_crd_returns_schema_and_conditions(mock_k8s_apis):
    api = mock_k8s_apis["apiextensions"]

    crd = MagicMock()
    crd.metadata.name = "trainjobs.trainer.kubeflow.org"
    crd.spec.group = "trainer.kubeflow.org"
    crd.spec.scope = "Namespaced"

    spec_schema = MagicMock()
    spec_schema.properties = {
        "numNodes": MagicMock(),
        "template": MagicMock(),
    }

    openapi_schema = MagicMock()
    openapi_schema.properties = {"spec": spec_schema}

    version = MagicMock()
    version.name = "v1"
    version.served = True
    version.storage = True
    version.schema = MagicMock()
    version.schema.open_apiv3_schema = openapi_schema
    crd.spec.versions = [version]

    condition = MagicMock()
    condition.type = "Established"
    condition.status = "True"
    crd.status.conditions = [condition]

    api.read_custom_resource_definition.return_value = crd

    result = inspect_crd("trainjobs.trainer.kubeflow.org")

    data = verify_tool_success(result)
    assert data["name"] == "trainjobs.trainer.kubeflow.org"
    assert data["group"] == "trainer.kubeflow.org"
    assert data["scope"] == "Namespaced"
    assert data["versions"] == [
        {
            "name": "v1",
            "served": True,
            "storage": True,
            "spec_fields": ["numNodes", "template"],
        }
    ]
    assert data["conditions"] == [{"type": "Established", "status": "True"}]

    api.read_custom_resource_definition.assert_called_once_with(
        name="trainjobs.trainer.kubeflow.org",
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


def test_inspect_crd_invalid_name_returns_kubernetes_error(mock_k8s_apis):
    api = mock_k8s_apis["apiextensions"]
    api.read_custom_resource_definition.side_effect = ApiException(status=400, reason="Bad Request")

    result = inspect_crd("not a valid/name")

    error = verify_tool_error(result, error_code=KUBERNETES_ERROR)
    assert "Bad Request" in error["error"]


def test_inspect_controller_logs_response(mock_k8s_apis, scan_default_namespaces):
    core = mock_k8s_apis["core_v1"]
    pod = _controller_pod("kubeflow-system")
    core.list_namespaced_pod.return_value = MagicMock(items=[pod])
    core.read_namespaced_pod_log.return_value = "controller started\nready"

    result = inspect_controller(view="logs", tail_lines=25)

    data = verify_tool_success(result)
    assert data["pod"] == "trainer-controller-manager-0"
    assert data["namespace"] == "kubeflow-system"
    assert data["logs"] == "controller started\nready"
    assert data["tail_lines"] == 25
    assert data["phase"] == "Running"

    core.read_namespaced_pod_log.assert_called_once_with(
        name="trainer-controller-manager-0",
        namespace="kubeflow-system",
        tail_lines=25,
        _request_timeout=mcp_utils.K8S_TIMEOUT,
    )


@pytest.mark.parametrize(
    ("tool", "api_key", "method", "kwargs"),
    [
        (
            inspect_crd,
            "apiextensions",
            "read_custom_resource_definition",
            {"name": "trainjobs.trainer.kubeflow.org"},
        ),
        (inspect_controller, "core_v1", "read_namespaced_pod_log", {}),
        (
            patch_runtime,
            "custom",
            "get_cluster_custom_object",
            {"name": "runtime-a", "patch": {"spec": {"labels": {"team": "a"}}}, "confirmed": True},
        ),
        (
            create_runtime,
            "custom",
            "create_cluster_custom_object",
            {"name": "runtime-a", "spec": {"template": {}}, "confirmed": True},
        ),
        (
            delete_runtime,
            "custom",
            "list_cluster_custom_object",
            {"name": "runtime-a", "confirmed": True},
        ),
        (
            delete_runtime,
            "custom",
            "delete_cluster_custom_object",
            {"name": "runtime-a", "confirmed": True},
        ),
    ],
)
@pytest.mark.parametrize("status", [401, 403, 500])
@pytest.mark.parametrize("wrapped", [False, True])
def test_platform_classifies_api_errors(
    mock_k8s_apis: dict[str, MagicMock],
    tool: Any,
    api_key: str,
    method: str,
    kwargs: dict[str, Any],
    status: int,
    wrapped: bool,
) -> None:
    error: Exception = ApiException(status=status)
    if wrapped:
        cause = error
        error = RuntimeError("Trainer request failed")
        error.__cause__ = cause
    getattr(mock_k8s_apis[api_key], method).side_effect = error
    result = tool(**kwargs)
    expected = PERMISSION_DENIED if status in (401, 403) else KUBERNETES_ERROR
    verify_tool_error(result, error_code=expected)
    if tool is delete_runtime and method == "list_cluster_custom_object":
        mock_k8s_apis["custom"].delete_cluster_custom_object.assert_not_called()


def test_inspect_controller_reports_config_failure_instead_of_missing_pod(
    mock_k8s_apis, monkeypatch
):
    """A config that cannot be read must not be reported as a missing controller."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)

    def _broken_config():
        raise ValueError("invalid TOML in the MCP config file")

    monkeypatch.setattr("kubeflow_mcp.core.config.load_config", _broken_config)
    mock_k8s_apis["core_v1"].list_namespaced_pod.return_value = MagicMock(items=[])

    result = inspect_controller()

    error = verify_tool_error(result, error_code=CONFIG_ERROR)
    assert "config" in error["error"].lower()
    assert "No controller pod found" not in error["error"]
    # Discovery stops at the config failure instead of scanning the default namespaces.
    mock_k8s_apis["core_v1"].list_namespaced_pod.assert_not_called()


def test_inspect_controller_config_failure_keeps_the_cause_out_of_the_response(
    mock_k8s_apis, monkeypatch
):
    """The caller gets a safe diagnostic: no config path, no parse detail, no cause."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)

    def _broken_config():
        raise ValueError(
            "while parsing a block mapping in /etc/kubeflow/mcp/config.yaml, line 4, column 12: "
            "auth_token: s3cr3t-token"
        )

    monkeypatch.setattr("kubeflow_mcp.core.config.load_config", _broken_config)

    result = inspect_controller()

    error = verify_tool_error(result, error_code=CONFIG_ERROR)
    rendered = f"{error['error']} {error.get('details') or {}}"
    assert "/etc/kubeflow" not in rendered
    assert "s3cr3t-token" not in rendered
    assert "line 4" not in rendered


def test_config_failure_keeps_the_loader_detail_out_of_the_server_logs(mock_k8s_apis, monkeypatch):
    """get_server_logs must not carry the config path or a token from the loader error."""
    import logging

    from kubeflow_mcp.core.health import get_server_logs
    from kubeflow_mcp.core.logging import BufferingHandler

    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)

    def _broken_config():
        raise ValueError(
            "while parsing a block mapping in /etc/kubeflow/mcp/config.yaml, line 4, column 12: "
            "auth_token: s3cr3t-token"
        )

    monkeypatch.setattr("kubeflow_mcp.core.config.load_config", _broken_config)

    handler = BufferingHandler()
    platform_logger = logging.getLogger("kubeflow_mcp.trainer.api.platform")
    platform_logger.addHandler(handler)
    try:
        inspect_controller()
        logs = verify_tool_success(get_server_logs())
    finally:
        platform_logger.removeHandler(handler)

    rendered = " ".join(entry["message"] for entry in logs["logs"])
    assert "Could not read the MCP config (ValueError)" in rendered
    assert "/etc/kubeflow" not in rendered
    assert "s3cr3t-token" not in rendered


def test_config_failure_is_reported_before_the_client_is_created(mock_k8s_apis, monkeypatch):
    """A broken kubeconfig must not mask the config failure and be counted as infrastructure."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)
    monkeypatch.setattr(
        "kubeflow_mcp.core.config.load_config",
        MagicMock(side_effect=ValueError("invalid TOML in the MCP config file")),
    )
    get_core = MagicMock(side_effect=RuntimeError("could not load kubeconfig"))
    monkeypatch.setattr("kubeflow_mcp.common.utils.get_core_v1_api", get_core)

    result = inspect_controller()

    verify_tool_error(result, error_code=CONFIG_ERROR)
    get_core.assert_not_called()


def test_config_failures_do_not_open_the_breaker(mock_k8s_apis, monkeypatch):
    """A config refusal is not an infrastructure failure, so it must not open the breaker."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)
    monkeypatch.setattr(
        "kubeflow_mcp.core.config.load_config",
        MagicMock(side_effect=ValueError("invalid TOML in the MCP config file")),
    )
    breaker = CircuitBreaker()

    for _ in range(breaker.failure_threshold + 1):
        result = inspect_controller()
        assert result["error_code"] == CONFIG_ERROR
        assert is_infrastructure_error(result) is False
        record_tool_result(breaker, result)

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0
    assert breaker.acquire() is not None


def test_find_controller_pod_raises_config_error_without_scanning(mock_k8s_apis, monkeypatch):
    """The config failure leaves _find_controller_pod directly, not after a scan."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)
    monkeypatch.setattr(
        "kubeflow_mcp.core.config.load_config",
        MagicMock(side_effect=ValueError("invalid TOML in the MCP config file")),
    )

    with pytest.raises(ControllerNamespaceConfigError):
        _find_controller_pod()

    mock_k8s_apis["core_v1"].list_namespaced_pod.assert_not_called()


def test_inspect_controller_stops_discovery_when_config_fails(mock_k8s_apis, monkeypatch):
    """A controller in a default namespace is not used when the config cannot be read."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)
    monkeypatch.setattr(
        "kubeflow_mcp.core.config.load_config",
        MagicMock(side_effect=ValueError("invalid TOML in the MCP config file")),
    )
    pod = MagicMock()
    pod.metadata.name = "kubeflow-trainer-controller-manager-abc"
    pod.metadata.namespace = "kubeflow"
    pod.status.phase = "Running"
    mock_k8s_apis["core_v1"].list_namespaced_pod.return_value = MagicMock(items=[pod])
    mock_k8s_apis["core_v1"].read_namespaced_pod_log.return_value = "controller log line"

    result = inspect_controller()

    error = verify_tool_error(result, error_code=CONFIG_ERROR)
    assert "config" in error["error"].lower()
    mock_k8s_apis["core_v1"].read_namespaced_pod_log.assert_not_called()


def test_inspect_controller_scans_defaults_when_config_loads_without_override(
    mock_k8s_apis, monkeypatch
):
    """A config that loads and sets no namespace keeps the default discovery."""
    monkeypatch.delenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE", raising=False)
    cfg = MagicMock()
    cfg.trainer.controller_namespace = None
    monkeypatch.setattr("kubeflow_mcp.core.config.load_config", lambda: cfg)
    pod = MagicMock()
    pod.metadata.name = "kubeflow-trainer-controller-manager-abc"
    pod.metadata.namespace = "kubeflow"
    pod.status.phase = "Running"
    mock_k8s_apis["core_v1"].list_namespaced_pod.return_value = MagicMock(items=[pod])
    mock_k8s_apis["core_v1"].read_namespaced_pod_log.return_value = "controller log line"

    result = inspect_controller()

    data = verify_tool_success(result)
    assert data["pod"] == "kubeflow-trainer-controller-manager-abc"
    assert data["namespace"] == "kubeflow"
