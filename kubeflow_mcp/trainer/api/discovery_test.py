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

"""Tests for trainer/api/discovery.py.

Covers discovery behavior, input validation, and status filter aliasing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client.exceptions import ApiException
from tests.common import RESOURCE_NOT_FOUND

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.utils import K8S_TIMEOUT
from kubeflow_mcp.conftest import (
    NOT_FOUND_NAME,
    VALID_JOB_NAME,
    verify_tool_error,
    verify_tool_success,
)
from kubeflow_mcp.trainer.api import discovery
from kubeflow_mcp.trainer.api.discovery import (
    _JOB_STATUS_FILTER_ALIASES,
    _get_runtime_image,
    _trainjob_runtime_to_mcp,
    get_runtime,
    get_training_job,
    list_runtimes,
    list_training_jobs,
)


class TestJobStatusFilterAliases:
    def test_succeeded_maps_to_complete(self):
        assert _JOB_STATUS_FILTER_ALIASES["Succeeded"] == "Complete"


@pytest.mark.parametrize("status", ["", "INVALID_STATUS", "completed", "Suspended"])
def test_list_training_jobs_rejects_invalid_status_before_sdk_call(status):
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace"
    ) as mock_client:
        result = list_training_jobs(status=status)

    verify_tool_error(result, error_code=ErrorCode.VALIDATION_ERROR)
    mock_client.assert_not_called()


def test_list_training_jobs_invalid_status_lists_supported_values():
    result = list_training_jobs(status="INVALID_STATUS")

    error = verify_tool_error(result, error_code=ErrorCode.VALIDATION_ERROR)
    assert error["details"] == {
        "supported_statuses": ["Complete", "Created", "Failed", "Running"],
        "aliases": {"Succeeded": "Complete"},
    }


@pytest.mark.parametrize("status", ["Created", "Running", "Complete", "Failed", "Succeeded"])
def test_list_training_jobs_accepts_supported_statuses(status):
    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.list_jobs.return_value = []
        result = list_training_jobs(status=status)

    verify_tool_success(result)


@pytest.mark.parametrize("status", [401, 403, 500])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("operation", ["client", "runtime", "list"])
def test_list_training_jobs_classifies_api_errors(
    status: int, wrapped: bool, operation: str
) -> None:
    error = ApiException(status=status)
    if wrapped:
        cause = error
        error = RuntimeError("Trainer SDK request failed")
        error.__cause__ = cause
    client = MagicMock()
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ) as factory:
        if operation == "client":
            factory.side_effect = error
        elif operation == "runtime":
            client.get_runtime.side_effect = error
        else:
            client.list_jobs.side_effect = error
        result = list_training_jobs(runtime="torch-distributed", namespace="team-b")

    expected = ErrorCode.PERMISSION_DENIED if status in (401, 403) else ErrorCode.SDK_ERROR
    details = verify_tool_error(result, error_code=expected)["details"]
    assert details["exception"] == type(error).__name__


@pytest.mark.parametrize(
    ("tool_name", "method", "factory"),
    [
        ("get_training_job", "get_job", "get_trainer_client_for_namespace"),
        ("list_runtimes", "list_runtimes", "get_trainer_client"),
        ("get_runtime", "get_runtime", "get_trainer_client"),
    ],
)
@pytest.mark.parametrize("status", [401, 403, 500])
@pytest.mark.parametrize("wrapped", [False, True])
def test_discovery_classifies_api_errors(
    tool_name: str, method: str, factory: str, status: int, wrapped: bool
) -> None:
    error: Exception = ApiException(status=status)
    if wrapped:
        cause = error
        error = RuntimeError("Trainer SDK request failed")
        error.__cause__ = cause
    client = MagicMock()
    getattr(client, method).side_effect = error
    kwargs = {} if tool_name == "list_runtimes" else {"name": "job-a"}
    with patch.object(discovery, factory, return_value=client):
        result = getattr(discovery, tool_name)(**kwargs)
    expected = ErrorCode.PERMISSION_DENIED if status in (401, 403) else ErrorCode.SDK_ERROR
    assert (
        verify_tool_error(result, error_code=expected)["details"]["exception"]
        == type(error).__name__
    )


@pytest.mark.parametrize(
    ("tool_name", "method", "factory"),
    [
        ("list_training_jobs", "list_jobs", "get_trainer_client_for_namespace"),
        ("get_training_job", "get_job", "get_trainer_client_for_namespace"),
        ("list_runtimes", "list_runtimes", "get_trainer_client"),
        ("get_runtime", "get_runtime", "get_trainer_client"),
    ],
)
@pytest.mark.parametrize("mode", ["full", "progressive"])
@pytest.mark.parametrize("status", [403, 500])
async def test_discovery_breaker_distinguishes_denials_from_outages(
    tool_name: str, method: str, factory: str, mode: str, status: int
) -> None:
    from fastmcp import Client

    from kubeflow_mcp.core.resilience import CircuitState, get_breaker
    from kubeflow_mcp.core.server import create_server

    breaker = get_breaker(tool_name)
    error = RuntimeError("Failed to list TrainJobs")
    error.__cause__ = ApiException(status=status)
    sdk_client = MagicMock()
    success = (
        SimpleNamespace(name="job-a", runtime=None, status="Running", steps=[])
        if tool_name in ("get_training_job", "get_runtime")
        else []
    )
    getattr(sdk_client, method).side_effect = [error] * breaker.failure_threshold + [success]
    with (
        patch.object(discovery, factory, return_value=sdk_client),
        patch.object(discovery, "get_training_job_status", return_value="Running"),
    ):
        async with Client(create_server(clients=["trainer"], mode=mode)) as client:
            for attempt in range(breaker.failure_threshold + 1):
                arguments = {}
                if tool_name in ("get_training_job", "get_runtime"):
                    arguments["name"] = "job-a"
                if factory == "get_trainer_client_for_namespace":
                    arguments["namespace"] = (
                        "team-b" if attempt < breaker.failure_threshold else "team-a"
                    )
                tool = tool_name
                if mode != "full":
                    arguments = {"tool_name": tool, "arguments": arguments}
                    tool = "execute_tool"
                response = await client.call_tool(tool, arguments, raise_on_error=False)
                result = response.structured_content
                if attempt < breaker.failure_threshold:
                    expected = ErrorCode.PERMISSION_DENIED if status == 403 else ErrorCode.SDK_ERROR
                    assert response.is_error
                    assert result["error_code"] == expected
                elif status == 403:
                    assert not response.is_error
                    assert result["success"] is True
                else:
                    assert result["error_code"] == ErrorCode.CIRCUIT_OPEN

    assert breaker.state == (CircuitState.CLOSED if status == 403 else CircuitState.OPEN)


class TestTrainjobRuntimeToMcp:
    def test_none_returns_none(self):
        assert _trainjob_runtime_to_mcp(None) is None

    def test_serializes_name(self):
        class FakeRuntime:
            name = "torchtune-llama"

        assert _trainjob_runtime_to_mcp(FakeRuntime()) == {"name": "torchtune-llama"}

    def test_empty_name_returns_none(self):
        class FakeRuntime:
            name = ""

        assert _trainjob_runtime_to_mcp(FakeRuntime()) is None


def test_get_training_job_returns_details(mock_trainer_client):
    result = get_training_job(name=VALID_JOB_NAME)
    data = verify_tool_success(result)
    assert data["name"] == VALID_JOB_NAME
    assert data["status"] == "Running"


@patch("kubeflow_mcp.common.utils.get_custom_objects_api")
@patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace")
@patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None)
def test_discovery_uses_reconciled_status_for_details_and_filters(_ns, mock_client_fn, mock_api_fn):
    job = SimpleNamespace(
        name="resumed-job",
        status="Created",
        num_nodes=1,
        runtime=None,
        steps=[SimpleNamespace(name="node-0", status="Running")],
    )
    mock_client_fn.return_value.get_job.return_value = job
    mock_client_fn.return_value.list_jobs.return_value = [job]
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "spec": {"suspend": False},
        "status": {"conditions": [{"type": "Suspended", "status": "False"}]},
    }
    details = get_training_job("resumed-job", namespace="workloads")
    assert details["data"]["status"] == "Running"
    listing = list_training_jobs(status="Running", namespace="workloads")
    assert listing["data"]["total"] == 1
    assert listing["data"]["jobs"][0]["status"] == "Running"


def test_get_training_job_not_found(mock_trainer_client):
    result = get_training_job(name=NOT_FOUND_NAME)
    verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)


@pytest.mark.parametrize(
    ("tool", "kwargs", "client_path"),
    [
        (
            get_training_job,
            {"name": "INVALID_NAME"},
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        ),
        (
            get_runtime,
            {"name": "INVALID_NAME"},
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
        ),
        (
            list_training_jobs,
            {"runtime": "INVALID_NAME"},
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        ),
    ],
)
def test_rejects_invalid_resource_name_before_calling_sdk(tool, kwargs, client_path):
    with patch(client_path) as mock_client:
        result = tool(**kwargs)

    assert result["success"] is False
    assert result["error_code"] == ErrorCode.VALIDATION_ERROR
    mock_client.assert_not_called()


@pytest.mark.parametrize(
    ("tool", "kwargs", "client_path"),
    [
        (
            get_runtime,
            {"name": "torchtune-llama3.2-1b"},
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
        ),
        (
            list_training_jobs,
            {"runtime": "torchtune-qwen2.5-1.5b"},
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        ),
    ],
)
def test_accepts_dotted_runtime_names(tool, kwargs, client_path):
    with patch(client_path) as mock_client:
        result = tool(**kwargs)

    assert result.get("error_code") != ErrorCode.VALIDATION_ERROR
    mock_client.assert_called_once()


class TestGetRuntime:
    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_get_runtime_extracts_sdk_trainer_metadata(self, mock_client_fn):
        mock_trainer = MagicMock()
        mock_trainer.framework = "torch"
        mock_trainer.image = "pytorch/pytorch:2.0"
        mock_trainer.num_nodes = 2
        mock_trainer.device = "gpu"
        mock_trainer.device_count = "4"
        mock_trainer.trainer_type.value = "CustomTrainer"

        mock_rt = MagicMock()
        mock_rt.name = "torch-distributed"
        mock_rt.trainer = mock_trainer
        mock_rt.pretrained_model = "meta-llama/Llama-3.2-1B"
        mock_rt.spec = None

        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt
        mock_client_fn.return_value = mock_client

        result = get_runtime("torch-distributed")
        assert result["success"] is True
        data = result["data"]
        assert data["name"] == "torch-distributed"
        assert data["framework"] == "torch"
        assert data["image"] == "pytorch/pytorch:2.0"
        assert data["num_nodes"] == 2
        assert data["device"] == "gpu"
        assert data["device_count"] == "4"
        assert data["trainer_type"] == "CustomTrainer"
        assert data["pretrained_model"] == "meta-llama/Llama-3.2-1B"

    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_get_runtime_with_real_sdk_runtime_objects(self, mock_client_fn):
        from kubeflow.trainer.types.types import (
            Runtime,
            RuntimeKind,
            RuntimeTrainer,
            TrainerType,
        )

        real_trainer = RuntimeTrainer(
            trainer_type=TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image="pytorch/pytorch:2.0-cuda11.8",
            num_nodes=0,
            device="gpu",
            device_count="4",
        )
        real_rt = Runtime(
            name="torch-distributed",
            trainer=real_trainer,
            kind=RuntimeKind.CLUSTER_TRAINING_RUNTIME,
            pretrained_model="meta-llama/Llama-3.2-1B",
        )

        mock_client = MagicMock()
        mock_client.get_runtime.return_value = real_rt
        mock_client_fn.return_value = mock_client

        result = get_runtime("torch-distributed")
        assert result["success"] is True
        data = result["data"]
        assert data["name"] == "torch-distributed"
        assert data["framework"] == "torch"
        assert data["image"] == "pytorch/pytorch:2.0-cuda11.8"
        assert data["num_nodes"] == 0
        assert data["device"] == "gpu"
        assert data["device_count"] == "4"
        assert data["trainer_type"] == "CustomTrainer"
        assert data["pretrained_model"] == "meta-llama/Llama-3.2-1B"

    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_get_runtime_spec_fallback(self, mock_client_fn):
        mock_rt = MagicMock()
        mock_rt.name = "custom-runtime"
        mock_rt.trainer = None
        mock_rt.pretrained_model = None

        mock_ml_policy = MagicMock()
        mock_ml_policy.torch = "torch"
        mock_ml_policy.mpi = None

        mock_replicated_job = MagicMock()
        mock_replicated_job.name = "worker"
        mock_replicated_job.template.spec.completions = 4

        mock_spec = MagicMock()
        mock_spec.ml_policy = mock_ml_policy
        mock_spec.template.spec.replicated_jobs = [mock_replicated_job]
        mock_rt.spec = mock_spec

        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt
        mock_client_fn.return_value = mock_client

        result = get_runtime("custom-runtime")
        assert result["success"] is True
        data = result["data"]
        assert data["name"] == "custom-runtime"
        assert data["framework"] == "torch"
        assert data["replicated_jobs"] == [{"name": "worker", "replicas": 4}]

    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_get_runtime_not_found(self, mock_client_fn):
        from kubernetes.client.exceptions import ApiException

        mock_client = MagicMock()
        mock_client.get_runtime.side_effect = ApiException(status=404, reason="Not Found")
        mock_client_fn.return_value = mock_client

        result = get_runtime("non-existent-runtime")
        assert result["success"] is False
        assert result["error_code"] == ErrorCode.RESOURCE_NOT_FOUND

    @patch("kubeflow_mcp.trainer.api.discovery._fetch_packages_via_pod")
    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_get_runtime_include_packages_passes_runtime_obj(
        self, mock_client_fn, mock_fetch_packages
    ):
        mock_rt = MagicMock()
        mock_rt.name = "torch-distributed"
        mock_rt.trainer.image = "pytorch/pytorch:2.0"
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt
        mock_client_fn.return_value = mock_client
        mock_fetch_packages.return_value = {"packages": [{"name": "torch", "version": "2.0"}]}

        result = get_runtime("torch-distributed", include_packages=True)
        assert result["success"] is True
        mock_fetch_packages.assert_called_once_with("torch-distributed", runtime_obj=mock_rt)
        assert result["data"]["packages"] == [{"name": "torch", "version": "2.0"}]

    def _make_mock_runtime(self):
        mock_rt = MagicMock()
        mock_rt.name = "torch-distributed"
        mock_rt.trainer.framework = "torch"
        mock_rt.trainer.image = "pytorch/pytorch:2.0"
        mock_rt.trainer.num_nodes = 2
        mock_rt.trainer.device = "gpu"
        mock_rt.trainer.device_count = "1"
        mock_rt.trainer.trainer_type = "Torch"
        mock_rt.pretrained_model = None
        mock_rt.replicated_jobs = None
        return mock_rt

    def test_get_runtime_include_packages_preserves_metadata_on_pod_poll_errors(self):
        from kubernetes.client.exceptions import ApiException

        mock_rt = self._make_mock_runtime()
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt

        with patch(
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client", return_value=mock_client
        ):
            baseline = get_runtime("torch-distributed", include_packages=False)
        assert baseline["success"] is True
        expected_meta = baseline["data"]

        cases = [
            (
                ApiException(status=404, reason="Not Found"),
                "deleted or evicted before polling status",
                ApiException(status=404, reason="Not Found"),
            ),
            (
                ApiException(status=403, reason="Forbidden"),
                "Permission denied while polling status",
                None,
            ),
            (
                TimeoutError("pod read timed out"),
                "Failed while polling status",
                None,
            ),
        ]

        for poll_exc, expected_msg, delete_side_effect in cases:
            mock_core = MagicMock()
            mock_core.read_namespaced_pod.side_effect = poll_exc
            if delete_side_effect is not None:
                mock_core.delete_namespaced_pod.side_effect = delete_side_effect

            with (
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                    return_value=mock_client,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                    return_value="pytorch/pytorch:2.0",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                    return_value="default",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                    return_value=None,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                    return_value="ml-engineer",
                ),
                patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                    return_value=mock_core,
                ),
            ):
                result = get_runtime("torch-distributed", include_packages=True)

            assert result["success"] is True
            for key, value in expected_meta.items():
                assert result["data"][key] == value
            assert expected_msg in result["data"]["packages_error"]
            assert "Runtime 'torch-distributed' not found" not in str(result)
            mock_core.delete_namespaced_pod.assert_called_once()

    def test_get_runtime_include_packages_preserves_metadata_on_log_read_errors(self):
        from kubernetes.client.exceptions import ApiException

        mock_rt = self._make_mock_runtime()
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt

        with patch(
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client", return_value=mock_client
        ):
            expected_meta = get_runtime("torch-distributed", include_packages=False)["data"]

        cases = [
            (
                "Succeeded",
                ApiException(status=404, reason="Not Found"),
                None,
                "deleted or evicted before reading logs",
            ),
            (
                "Succeeded",
                ApiException(status=403, reason="Forbidden"),
                None,
                "Permission denied while reading logs",
            ),
            (
                "Succeeded",
                TimeoutError("log read timed out"),
                None,
                "Failed while reading logs",
            ),
            (
                "Failed",
                ApiException(status=404, reason="Not Found"),
                None,
                "deleted or evicted before reading logs",
            ),
            (
                "Failed",
                TimeoutError("log read timed out"),
                None,
                "Failed while reading logs",
            ),
            ("Succeeded", None, None, "returned no log output"),
            ("Succeeded", None, "", "returned no log output"),
            ("Succeeded", None, "   \n\t  ", "returned no log output"),
        ]

        for phase, log_exc, log_value, expected_msg in cases:
            mock_core = MagicMock()
            mock_core.read_namespaced_pod.return_value = MagicMock(status=MagicMock(phase=phase))
            if log_exc is not None:
                mock_core.read_namespaced_pod_log.side_effect = log_exc
            else:
                mock_core.read_namespaced_pod_log.return_value = log_value

            with (
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                    return_value=mock_client,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                    return_value="pytorch/pytorch:2.0",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                    return_value="default",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                    return_value=None,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                    return_value="ml-engineer",
                ),
                patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                    return_value=mock_core,
                ),
            ):
                result = get_runtime("torch-distributed", include_packages=True)

            assert result["success"] is True
            for key, value in expected_meta.items():
                assert result["data"][key] == value
            assert expected_msg in result["data"]["packages_error"]
            if phase == "Failed":
                assert "pip-list pod failed" in result["data"]["packages_error"]
            assert "Runtime 'torch-distributed' not found" not in str(result)
            mock_core.delete_namespaced_pod.assert_called_once()

    def test_get_runtime_include_packages_preserves_metadata_on_setup_errors(self):
        from kubernetes.client.exceptions import ApiException

        mock_rt = self._make_mock_runtime()
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt

        with (
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                return_value=mock_client,
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                return_value="pytorch/pytorch:2.0",
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                return_value="ml-engineer",
            ),
            patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                side_effect=RuntimeError("no kubeconfig"),
            ),
        ):
            ns_err_result = get_runtime("torch-distributed", include_packages=True)

        assert ns_err_result["success"] is True
        assert ns_err_result["data"]["name"] == "torch-distributed"
        assert "no kubeconfig" in ns_err_result["data"]["packages_error"]

        with (
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                return_value=mock_client,
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                return_value="pytorch/pytorch:2.0",
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                return_value="default",
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                return_value=None,
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                return_value="ml-engineer",
            ),
            patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                side_effect=ApiException(status=403, reason="Forbidden"),
            ),
        ):
            api_err_result = get_runtime("torch-distributed", include_packages=True)

        assert api_err_result["success"] is True
        assert api_err_result["data"]["name"] == "torch-distributed"
        assert "Failed to create pip-list pod" in api_err_result["data"]["packages_error"]
        assert "Forbidden" in api_err_result["data"]["packages_error"]

    def test_get_runtime_include_packages_pod_error_does_not_trip_breaker_or_emit_next(self):
        from kubernetes.client.exceptions import ApiException

        from kubeflow_mcp.core.resilience import CircuitState, get_breaker, reset_breakers
        from kubeflow_mcp.core.server import _audit_wrap

        mock_rt = self._make_mock_runtime()
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt
        mock_core = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404, reason="Not Found")

        wrapped = _audit_wrap(get_runtime)
        reset_breakers()
        breaker = get_breaker("get_runtime")
        try:
            with (
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                    return_value=mock_client,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                    return_value="pytorch/pytorch:2.0",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                    return_value="default",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                    return_value=None,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                    return_value="ml-engineer",
                ),
                patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                    return_value=mock_core,
                ),
            ):
                for _ in range(5):
                    res = wrapped(name="torch-distributed", include_packages=True)
                    assert res["success"] is True
                    assert res["data"]["name"] == "torch-distributed"
                    assert "packages_error" in res["data"]
                    assert "next" not in res.get("_meta", {})

                assert breaker.state == CircuitState.CLOSED
                assert breaker.failure_count == 0

                breaker.failure_count = 2
                res_keeps_failures = wrapped(name="torch-distributed", include_packages=True)
                assert res_keeps_failures["success"] is True
                assert breaker.failure_count == 2

                breaker.state = CircuitState.HALF_OPEN
                breaker.half_open_calls = 0
                breaker._half_open_successes = 2
                half_open_res = wrapped(name="torch-distributed", include_packages=True)
                assert half_open_res["success"] is True
                assert breaker.state == CircuitState.HALF_OPEN
                assert breaker._half_open_successes == 2
                assert breaker.half_open_calls == 0

                mock_core.read_namespaced_pod.side_effect = None
                mock_core.read_namespaced_pod.return_value = MagicMock(
                    status=MagicMock(phase="Succeeded")
                )
                mock_core.read_namespaced_pod_log.return_value = "Package Version\ntorch 2.5.1\n"
                valid_res = wrapped(name="torch-distributed", include_packages=True)
                assert valid_res["success"] is True
                assert valid_res["data"]["packages"] == [{"name": "torch", "version": "2.5.1"}]
        finally:
            reset_breakers()

    def test_get_runtime_include_packages_create_timeout_attempts_cleanup(self):
        from kubernetes.client.exceptions import ApiException

        mock_rt = self._make_mock_runtime()
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt

        scenarios = [
            (TimeoutError("create timed out"), None, True),
            (TimeoutError("create timed out"), ApiException(status=404, reason="Not Found"), True),
            (TimeoutError("create timed out"), RuntimeError("delete failed"), True),
            (ApiException(status=403, reason="Forbidden"), None, False),
        ]

        for create_exc, delete_exc, expect_delete in scenarios:
            mock_core = MagicMock()
            mock_core.create_namespaced_pod.side_effect = create_exc
            if delete_exc is not None:
                mock_core.delete_namespaced_pod.side_effect = delete_exc

            with (
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_client",
                    return_value=mock_client,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                    return_value="pytorch/pytorch:2.0",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                    return_value="default",
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                    return_value=None,
                ),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                    return_value="ml-engineer",
                ),
                patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
                patch(
                    "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                    return_value=mock_core,
                ),
            ):
                result = get_runtime("torch-distributed", include_packages=True)

            assert result["success"] is True
            assert result["data"]["name"] == "torch-distributed"
            assert "Failed to create pip-list pod" in result["data"]["packages_error"]
            if expect_delete:
                mock_core.delete_namespaced_pod.assert_called_once()
                cleanup_kwargs = mock_core.delete_namespaced_pod.call_args.kwargs
                assert cleanup_kwargs["_request_timeout"] == K8S_TIMEOUT
            else:
                mock_core.delete_namespaced_pod.assert_not_called()


class TestGetRuntimeImage:
    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_extracts_image_from_passed_runtime_obj(self, mock_client_fn):
        mock_rt = MagicMock()
        mock_rt.trainer.image = "docker.io/kubeflow/passed:v1"

        image = _get_runtime_image("torchtune-llama", runtime_obj=mock_rt)
        assert image == "docker.io/kubeflow/passed:v1"
        mock_client_fn.assert_not_called()

    def test_extracts_image_from_real_sdk_runtime_obj(self):
        from kubeflow.trainer.types.types import Runtime, RuntimeKind, RuntimeTrainer, TrainerType

        real_trainer = RuntimeTrainer(
            trainer_type=TrainerType.CUSTOM_TRAINER,
            framework="torch",
            image="docker.io/kubeflow/real-trainer:v1",
        )
        real_rt = Runtime(
            name="real-runtime",
            trainer=real_trainer,
            kind=RuntimeKind.CLUSTER_TRAINING_RUNTIME,
        )

        image = _get_runtime_image("real-runtime", runtime_obj=real_rt)
        assert image == "docker.io/kubeflow/real-trainer:v1"

    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_extracts_image_from_sdk_runtime(self, mock_client_fn):
        mock_rt = MagicMock()
        mock_rt.trainer.image = "docker.io/kubeflow/trainer:v2"
        mock_client = MagicMock()
        mock_client.get_runtime.return_value = mock_rt
        mock_client_fn.return_value = mock_client

        image = _get_runtime_image("torchtune-llama")
        assert image == "docker.io/kubeflow/trainer:v2"

    @patch("kubeflow_mcp.trainer.api.discovery.get_custom_objects_api")
    @patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client")
    def test_fallback_to_custom_objects_api(self, mock_client_fn, mock_custom_api_fn):
        mock_client_fn.side_effect = RuntimeError("SDK runtime lookup failed")

        mock_custom_api = MagicMock()
        mock_custom_api.get_cluster_custom_object.return_value = {
            "spec": {
                "template": {
                    "spec": {
                        "replicatedJobs": [
                            {
                                "template": {
                                    "spec": {
                                        "template": {
                                            "spec": {
                                                "containers": [
                                                    {"image": "docker.io/kubeflow/fallback:v1"}
                                                ]
                                            }
                                        }
                                    }
                                }
                            }
                        ]
                    }
                }
            }
        }
        mock_custom_api_fn.return_value = mock_custom_api

        image = _get_runtime_image("cluster-runtime")
        assert image == "docker.io/kubeflow/fallback:v1"


# ---------------------------------------------------------------------------
# list_training_jobs
# ---------------------------------------------------------------------------


def _fake_job(name, status="Running", runtime_name="torch-tune", created_at=None):
    runtime = SimpleNamespace(name=runtime_name) if runtime_name else None
    return SimpleNamespace(
        name=name,
        status=status,
        runtime=runtime,
        creation_timestamp=created_at,
    )


def _fake_runtime(name):
    return SimpleNamespace(name=name)


def test_list_training_jobs_returns_all_when_no_filters():
    client = MagicMock()
    client.list_jobs.return_value = [_fake_job("job-a"), _fake_job("job-b")]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()
    assert result["success"] is True
    assert result["data"]["total"] == 2
    assert result["data"]["returned"] == 2
    assert result["data"]["has_more"] is False


def test_list_training_jobs_includes_creation_timestamp():
    created_at = datetime(2026, 10, 14, 9, 30, tzinfo=timezone.utc)
    client = MagicMock()
    client.list_jobs.return_value = [_fake_job("job-a", created_at=created_at)]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()

    assert result["data"]["jobs"][0]["created_at"] == "2026-10-14T09:30:00+00:00"


def test_list_training_jobs_returns_none_when_creation_timestamp_missing():
    client = MagicMock()
    client.list_jobs.return_value = [_fake_job("job-a")]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()

    assert result["data"]["jobs"][0]["created_at"] is None


def test_list_training_jobs_filters_by_status():
    client = MagicMock()
    client.list_jobs.return_value = [
        _fake_job("job-running", status="Running"),
        _fake_job("job-complete", status="Complete"),
    ]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs(status="Running")
    assert result["data"]["total"] == 1
    assert result["data"]["jobs"][0]["name"] == "job-running"


def test_list_training_jobs_succeeded_alias_maps_to_complete():
    client = MagicMock()
    client.list_jobs.return_value = [_fake_job("job-done", status="Complete")]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs(status="Succeeded")
    assert result["data"]["total"] == 1


def test_list_training_jobs_empty_list_on_fresh_cluster():
    client = MagicMock()
    client.list_jobs.return_value = []
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()
    assert result["data"] == {
        "jobs": [],
        "total": 0,
        "returned": 0,
        "has_more": False,
    }


def test_list_training_jobs_reports_truncation_metadata():
    client = MagicMock()
    client.list_jobs.return_value = [
        _fake_job("job-a"),
        _fake_job("job-b"),
        _fake_job("job-c"),
    ]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs(limit=2)

    assert result["data"]["total"] == 3
    assert result["data"]["returned"] == 2
    assert result["data"]["has_more"] is True
    assert [job["name"] for job in result["data"]["jobs"]] == ["job-a", "job-b"]


def test_list_training_jobs_orders_newest_first_before_limit():
    # Kubernetes returns custom objects in name order; here the newest job ("zzz-new")
    # is name-last, so an unordered limit would drop it.
    client = MagicMock()
    client.list_jobs.return_value = [
        _fake_job("aaa-old", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc)),
        _fake_job("mmm-mid", created_at=datetime(2026, 6, 1, tzinfo=timezone.utc)),
        _fake_job("zzz-new", created_at=datetime(2026, 11, 1, tzinfo=timezone.utc)),
    ]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs(limit=2)

    # The two newest come back, newest first — not the name-ordered first two.
    assert [job["name"] for job in result["data"]["jobs"]] == ["zzz-new", "mmm-mid"]
    assert result["data"]["total"] == 3
    assert result["data"]["has_more"] is True


def test_list_training_jobs_without_timestamps_sort_last():
    client = MagicMock()
    client.list_jobs.return_value = [
        _fake_job("no-ts", created_at=None),
        _fake_job("has-ts", created_at=datetime(2026, 5, 1, tzinfo=timezone.utc)),
    ]
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()

    assert [job["name"] for job in result["data"]["jobs"]] == ["has-ts", "no-ts"]


def test_list_training_jobs_sdk_error_wrapped_as_tool_error():
    client = MagicMock()
    client.list_jobs.side_effect = RuntimeError("cluster unreachable")
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = list_training_jobs()
    assert result["success"] is False
    assert result["error_code"] == ErrorCode.SDK_ERROR


# ---------------------------------------------------------------------------
# list_runtimes
# ---------------------------------------------------------------------------


def test_list_runtimes_success():
    client = MagicMock()
    client.list_runtimes.return_value = [
        _fake_runtime("torch-tune"),
        _fake_runtime("torch-distributed"),
    ]
    with patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client", return_value=client):
        result = list_runtimes()
    assert result["success"] is True
    assert result["data"]["total"] == 2


def test_list_runtimes_empty_when_none_installed():
    client = MagicMock()
    client.list_runtimes.return_value = []
    with patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client", return_value=client):
        result = list_runtimes()
    assert result["data"] == {"runtimes": [], "total": 0}


def test_list_runtimes_sdk_error_wrapped():
    client = MagicMock()
    client.list_runtimes.side_effect = RuntimeError("api server down")
    with patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client", return_value=client):
        result = list_runtimes()
    assert result["success"] is False
    assert result["error_code"] == ErrorCode.SDK_ERROR


# ---------------------------------------------------------------------------
# get_training_job — net-new status/next-steps coverage
# ---------------------------------------------------------------------------


def test_get_training_job_failed_status_suggests_diagnostics():
    client = MagicMock()
    client.get_job.return_value = _fake_job("job-a", status="Failed")
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = get_training_job("job-a")
    next_steps = result["data"]["next_steps"]
    assert any("get_training_events" in step for step in next_steps)
    assert any("get_training_logs" in step for step in next_steps)


def test_get_training_job_includes_creation_timestamp():
    created_at = datetime(2026, 10, 14, 9, 30, tzinfo=timezone.utc)
    client = MagicMock()
    client.get_job.return_value = _fake_job("job-a", created_at=created_at)
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = get_training_job("job-a")

    assert result["data"]["created_at"] == "2026-10-14T09:30:00+00:00"


def test_get_training_job_complete_status_has_no_next_steps():
    client = MagicMock()
    client.get_job.return_value = _fake_job("job-a", status="Complete")
    with patch(
        "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
        return_value=client,
    ):
        result = get_training_job("job-a")
    assert "next_steps" not in result["data"]


def test_get_training_job_namespace_not_allowed_short_circuits():
    from kubeflow_mcp.common.types import ToolError as ToolErrorModel

    with patch(
        "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
        return_value=ToolErrorModel(error="namespace blocked", error_code="PERMISSION_DENIED"),
    ):
        result = get_training_job("job-a", namespace="restricted")

    assert result["success"] is False
    assert result["error_code"] == ErrorCode.PERMISSION_DENIED


def test_list_training_jobs_runtime_not_found():
    from kubernetes.client.exceptions import ApiException

    from kubeflow_mcp.core.resilience import CircuitState, get_breaker
    from kubeflow_mcp.core.server import _audit_wrap

    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.get_runtime.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        result = list_training_jobs(runtime="nonexistent-runtime")

    error = verify_tool_error(result, error_code=RESOURCE_NOT_FOUND)
    assert "TrainingRuntime 'nonexistent-runtime' not found" in error["error"]
    assert error["hint"] == "Use list_runtimes to find available runtimes"

    wrapped = _audit_wrap(list_training_jobs)
    breaker = get_breaker("list_training_jobs")

    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.get_runtime.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        for _ in range(5):
            res = wrapped(runtime="nonexistent-runtime")
            assert res["success"] is False
            assert res["error_code"] == RESOURCE_NOT_FOUND

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0

    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.list_jobs.return_value = []
        valid_res = wrapped()
        assert valid_res["success"] is True


def test_list_training_jobs_list_jobs_404_returns_sdk_error():
    from kubernetes.client.exceptions import ApiException

    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.get_runtime.return_value = _fake_runtime("torch-distributed")
        mock_client.return_value.list_jobs.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        result = list_training_jobs(runtime="torch-distributed")

    error = verify_tool_error(result, error_code=ErrorCode.SDK_ERROR)
    assert "TrainingRuntime 'torch-distributed' not found" not in error["error"]

    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as mock_client,
    ):
        mock_client.return_value.get_runtime.side_effect = ApiException(
            status=500, reason="Internal Server Error"
        )
        result = list_training_jobs(runtime="torch-distributed")

    verify_tool_error(result, error_code=ErrorCode.SDK_ERROR)


# ─── get_training_job steps ─────────────────────────────────────────────────


def _step(name, status, pod=None):
    return SimpleNamespace(
        name=name, status=status, pod_name=pod or f"pod-{name}", device="cpu", device_count="1"
    )


def _job_with_steps(steps, status="Running", num_nodes=2):
    job = _fake_job("job-a", status=status)
    job.steps = steps
    job.num_nodes = num_nodes
    return job


def _get_job(job):
    with (
        patch("kubeflow_mcp.trainer.api.discovery.check_namespace_allowed", return_value=None),
        patch("kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace") as client,
    ):
        client.return_value.get_job.return_value = job
        return get_training_job(name="job-a")


def test_get_training_job_reports_steps_sorted_with_summary():
    job = _job_with_steps(
        [
            _step("node-1", "Pending"),
            _step("dataset-initializer", "Succeeded"),
            _step("node-0", "Running"),
            _step("model-initializer", None),
        ]
    )

    data = verify_tool_success(_get_job(job))

    assert [s["name"] for s in data["steps"]] == [
        "dataset-initializer",
        "model-initializer",
        "node-0",
        "node-1",
    ]
    assert data["steps"][2] == {
        "name": "node-0",
        "status": "Running",
        "pod": "pod-node-0",
        "device": "cpu",
        "device_count": "1",
    }
    assert data["steps"][1]["status"] == "Unknown"
    assert data["step_summary"] == {
        "total": 4,
        "by_status": {"Pending": 1, "Running": 1, "Succeeded": 1, "Unknown": 1},
        "truncated": False,
    }
    assert data["num_nodes"] == 2


def test_get_training_job_points_at_failed_step_logs():
    job = _job_with_steps([_step("node-0", "Running"), _step("node-1", "Failed")])

    data = verify_tool_success(_get_job(job))

    assert data["next_steps"][0] == ("get_training_logs(name='job-a', step='node-1') — failed step")


def test_get_training_job_pending_steps_suggest_events():
    job = _job_with_steps([_step("node-0", "Pending")])

    data = verify_tool_success(_get_job(job))

    assert any("pods pending" in hint for hint in data["next_steps"])


def test_get_training_job_without_steps_returns_empty_list():
    data = verify_tool_success(_get_job(_fake_job("job-a", status="Created")))

    assert data["steps"] == []
    assert data["step_summary"] == {"total": 0, "by_status": {}, "truncated": False}
    assert "num_nodes" not in data


def test_get_training_job_bounds_the_step_list():
    from kubeflow_mcp.trainer.api.discovery import MAX_JOB_STEPS

    steps = [_step(f"node-{i:02d}", "Running") for i in range(MAX_JOB_STEPS + 8)]

    data = verify_tool_success(_get_job(_job_with_steps(steps, num_nodes=len(steps))))

    assert len(data["steps"]) == MAX_JOB_STEPS
    assert data["step_summary"]["total"] == MAX_JOB_STEPS + 8
    assert data["step_summary"]["truncated"] is True
    assert data["step_summary"]["by_status"] == {"Running": MAX_JOB_STEPS + 8}


def test_get_training_job_keeps_failed_step_beyond_the_cap():
    from kubeflow_mcp.trainer.api.discovery import MAX_JOB_STEPS

    count = MAX_JOB_STEPS + 8
    steps = [_step(f"node-{i:02d}", "Running") for i in range(count - 1)]
    steps.append(_step(f"node-{count - 1:02d}", "Failed"))

    data = verify_tool_success(_get_job(_job_with_steps(steps, num_nodes=count)))

    failed_name = f"node-{count - 1:02d}"
    assert data["steps"][0]["name"] == failed_name
    assert len(data["steps"]) == MAX_JOB_STEPS
    assert data["step_summary"]["by_status"]["Failed"] == 1
    assert data["next_steps"][0] == (
        f"get_training_logs(name='job-a', step='{failed_name}') — failed step"
    )


class TestFetchPackagesPodLog:
    """How the pip-list pod's log is read and interpreted."""

    PIP_COLUMNS = (
        "Package                                  Version              Editable project location\n"
        "---------------------------------------- -------------------- -------------------------\n"
        "accelerate                               1.11.0\n"
        "torch                                    2.5.1+cu121\n"
    )

    def _fetch(self, logs, persona="data-scientist", read_only=False):
        from kubeflow_mcp.trainer.api.discovery import _fetch_packages_via_pod

        pod = MagicMock()
        pod.status.phase = "Succeeded"
        core = MagicMock()
        core.read_namespaced_pod.return_value = pod
        core.read_namespaced_pod_log.return_value = logs
        self.core = core
        mod = "kubeflow_mcp.trainer.api.discovery"
        with (
            patch(f"{mod}._get_runtime_image", return_value="img"),
            patch(f"{mod}.get_trainer_effective_namespace", return_value="ns"),
            patch(f"{mod}.check_namespace_allowed", return_value=None),
            patch(f"{mod}.get_core_v1_api", return_value=core),
            patch(f"{mod}.get_effective_persona", return_value=persona),
            patch(f"{mod}.is_read_only", return_value=read_only),
        ):
            return _fetch_packages_via_pod("rt")

    @pytest.mark.parametrize(
        ("persona", "read_only"),
        [("readonly", False), ("data-scientist", True), ("platform-admin", True)],
    )
    def test_no_pod_for_read_only_callers(self, persona, read_only):
        """get_runtime is read-only: it must not create a Pod for readonly or read_only."""
        result = self._fetch("Package Version\nnumpy 2.0.0\n", persona, read_only)
        assert "creates a Pod" in result["packages_error"]
        self.core.create_namespaced_pod.assert_not_called()

    @pytest.mark.parametrize("persona", ["data-scientist", "ml-engineer", "platform-admin"])
    def test_pod_created_for_training_personas(self, persona):
        assert self._fetch("Package Version\nnumpy 2.0.0\n", persona)["total"] == 1
        self.core.create_namespaced_pod.assert_called_once()

    @pytest.mark.parametrize(
        ("persona", "policy", "expect_pod"),
        [
            # a policy that strips every training tool leaves nothing that justifies a Pod
            ("data-scientist", {"deny": ["category:training"]}, False),
            ("platform-admin", {"deny": ["category:training"]}, False),
            # one remaining training tool is enough
            ("data-scientist", {"deny": ["fine_tune", "run_container_training"]}, True),
        ],
    )
    def test_policy_deny_is_respected(self, persona, policy, expect_pod):
        from kubeflow_mcp.trainer.api.discovery import _can_create_pods

        mod = "kubeflow_mcp.trainer.api.discovery"
        with (
            patch(f"{mod}.get_effective_persona", return_value=persona),
            patch(f"{mod}.is_read_only", return_value=False),
            patch("kubeflow_mcp.core.policy._get_cached_policy", return_value={"policy": policy}),
        ):
            assert _can_create_pods() is expect_pod

    def test_missing_pip_is_reported_instead_of_parsed(self):
        """The pod command's own fallback text is not a package list."""
        result = self._fetch("pip not found\n")
        assert result == {"packages_error": "pip is not installed in the runtime image"}

    def test_missing_pip_after_partial_output_is_reported(self):
        """Both pip calls can fail after printing part of a list; the fallback still wins."""
        result = self._fetch("Package Version\nnumpy 2.0.0\npip not found\n")
        assert result == {"packages_error": "pip is not installed in the runtime image"}

    def test_log_is_read_from_the_start_not_tailed(self):
        """A tail drops the first packages of a large image, and the header with them."""
        self._fetch("Package Version\nnumpy 2.0.0\n")
        kwargs = self.core.read_namespaced_pod_log.call_args.kwargs
        assert "tail_lines" not in kwargs
        assert kwargs["limit_bytes"] >= 1024 * 1024

    def test_header_and_separator_rows_are_not_packages(self):
        result = self._fetch(self.PIP_COLUMNS)
        assert result == {
            "packages": [
                {"name": "accelerate", "version": "1.11.0"},
                {"name": "torch", "version": "2.5.1+cu121"},
            ],
            "total": 2,
        }

    @pytest.mark.parametrize("width", [3, 7, 40])
    def test_separator_row_of_any_width_is_skipped(self, width):
        dashes = "-" * width
        result = self._fetch(f"Package Version\n{dashes} {dashes}\nnumpy 2.0.0\n")
        assert result["packages"] == [{"name": "numpy", "version": "2.0.0"}]
        assert result["total"] == 1

    def test_poll_handles_none_pod_status_before_succeeding(self):
        from kubeflow_mcp.trainer.api.discovery import _fetch_packages_via_pod

        mock_rt = MagicMock()
        mock_rt.trainer.image = "pytorch/pytorch:2.0"
        mock_core = MagicMock()
        mock_core.read_namespaced_pod.side_effect = [
            MagicMock(status=None),
            MagicMock(status=MagicMock(phase=None)),
            MagicMock(status=MagicMock(phase="Succeeded")),
        ]
        mock_core.read_namespaced_pod_log.return_value = "Package Version\nnumpy 2.0.0\n"

        with (
            patch(
                "kubeflow_mcp.trainer.api.discovery._get_runtime_image",
                return_value="pytorch/pytorch:2.0",
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_trainer_effective_namespace",
                return_value="default",
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.check_namespace_allowed",
                return_value=None,
            ),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_effective_persona",
                return_value="ml-engineer",
            ),
            patch("kubeflow_mcp.trainer.api.discovery.is_read_only", return_value=False),
            patch(
                "kubeflow_mcp.trainer.api.discovery.get_core_v1_api",
                return_value=mock_core,
            ),
            patch("kubeflow_mcp.trainer.api.discovery.time.sleep", return_value=None),
        ):
            result = _fetch_packages_via_pod("torch-distributed", runtime_obj=mock_rt)

        assert result == {"packages": [{"name": "numpy", "version": "2.0.0"}], "total": 1}
        assert mock_core.read_namespaced_pod.call_count == 3
        mock_core.delete_namespaced_pod.assert_called_once()


@pytest.fixture(autouse=True)
def _offline_pod_diagnostics():
    """Pod detail parsing is exercised separately with Kubernetes model fixtures."""
    with patch("kubeflow_mcp.trainer.api.discovery.get_training_pod_diagnostics", return_value={}):
        yield


def test_job_details_include_pod_diagnostics():
    client = MagicMock()
    client.get_job.return_value = _fake_job("job-a", status="Created")
    diagnostics = {
        "pods": [{"name": "node-0", "phase": "Pending"}],
        "blocking_reasons": ["Unschedulable"],
    }
    with (
        patch(
            "kubeflow_mcp.trainer.api.discovery.get_trainer_client_for_namespace",
            return_value=client,
        ),
        patch(
            "kubeflow_mcp.trainer.api.discovery.get_training_pod_diagnostics",
            return_value=diagnostics,
        ) as read,
    ):
        result = get_training_job("job-a", namespace="workloads")
    assert result["data"]["pods"] == diagnostics["pods"]
    assert result["data"]["blocking_reasons"] == ["Unschedulable"]
    read.assert_called_once_with("job-a", "workloads")
