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

"""Tests for trainer/api/monitoring.py — logs, events, wait, failure hints."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
from kubeflow.trainer.constants import constants as trainer_constants
from kubernetes.client.exceptions import ApiException
from tests.common import TestCase
from urllib3.response import HTTPResponse

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.failures import FAILURE_PATTERNS, extract_failure_hint
from kubeflow_mcp.core.resilience import CircuitState, get_breaker
from kubeflow_mcp.core.server import _audit_wrap
from kubeflow_mcp.trainer.api import monitoring
from kubeflow_mcp.trainer.api.monitoring import (
    MAX_CURSOR_CHARS,
    MAX_LINE_CHARS,
    MAX_LOG_BUFFER_LINES,
    MAX_LOG_LINES,
    get_training_events,
    get_training_logs,
    wait_for_training,
)


@pytest.mark.parametrize(
    ("tool_name", "method"),
    [
        ("get_training_logs", "get_job_logs"),
        ("get_training_events", "get_job_events"),
        ("wait_for_training", "wait_for_job_status"),
    ],
)
@pytest.mark.parametrize("status", [401, 403, 404, 500])
@pytest.mark.parametrize("wrapped", [False, True])
def test_monitoring_classifies_api_errors(
    tool_name: str, method: str, status: int, wrapped: bool
) -> None:
    error: Exception = ApiException(status=status)
    if wrapped:
        cause = error
        error = RuntimeError("Trainer SDK request failed")
        error.__cause__ = cause
    client = MagicMock()
    getattr(client, method).side_effect = error
    with patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client):
        result = getattr(monitoring, tool_name)(name="job-a", namespace="team-b")
    expected = (
        ErrorCode.PERMISSION_DENIED
        if status in (401, 403)
        else ErrorCode.RESOURCE_NOT_FOUND
        if status == 404
        else ErrorCode.SDK_ERROR
    )
    assert result["success"] is False
    assert result["error_code"] == expected
    assert result["details"]["exception"] == type(error).__name__


@pytest.mark.parametrize(
    ("tool_name", "method", "success"),
    [
        ("get_training_logs", "get_job_logs", ["Training output"]),
        ("get_training_events", "get_job_events", []),
        ("wait_for_training", "wait_for_job_status", SimpleNamespace(status="Complete")),
    ],
)
@pytest.mark.parametrize("status", [403, 500])
def test_monitoring_breaker_distinguishes_denials_from_outages(
    tool_name: str, method: str, success: object, status: int
) -> None:
    breaker = get_breaker(tool_name)
    error = RuntimeError("Trainer SDK request failed")
    error.__cause__ = ApiException(status=status)
    client = MagicMock()
    getattr(client, method).side_effect = [error] * breaker.failure_threshold + [success]
    wrapped = _audit_wrap(getattr(monitoring, tool_name))
    with patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client):
        for _ in range(breaker.failure_threshold):
            result = wrapped(name="job-a", namespace="team-b")
            expected = ErrorCode.PERMISSION_DENIED if status == 403 else ErrorCode.SDK_ERROR
            assert result["error_code"] == expected
        result = wrapped(name="job-a", namespace="team-a")
    if status == 403:
        assert result["success"] is True
        assert breaker.state == CircuitState.CLOSED
    else:
        assert result["error_code"] == ErrorCode.CIRCUIT_OPEN
        assert breaker.state == CircuitState.OPEN


def test_extract_failure_hint_openshift_pip_error():
    # Test exact PermissionError trace
    logs = (
        "Installing collected packages: torch\n"
        "PermissionError: [Errno 13] Permission denied: '/.local'\n"
        "ERROR: Job failed"
    )
    hint = extract_failure_hint(logs)
    assert hint is not None
    assert hint["category"] == "OPENSHIFT_PIP_ERROR"
    assert "On OpenShift under a restricted SCC" in hint["suggestion"]
    assert "Do NOT use the 'packages' parameter" in hint["suggestion"]

    # Test generic permission denied on /.local
    logs_generic = "Permission denied: '/.local/bin/pip'"
    hint_generic = extract_failure_hint(logs_generic)
    assert hint_generic is not None
    assert hint_generic["category"] == "OPENSHIFT_PIP_ERROR"


def test_extract_failure_hint_generic_permission_error():
    # Test a generic permission error does not trigger OpenShift pip error
    logs = "PermissionError: [Errno 13] Permission denied: '/workspace/data.csv'"
    hint = extract_failure_hint(logs)
    assert hint is not None
    assert hint["category"] == "PERMISSION_ERROR"
    assert "Check service account permissions" in hint["suggestion"]


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="CUDA OOM detected",
            config={
                "log_line": "CUDA out of memory. Tried to allocate 2.00 GiB",
                "expected_category": "OOM",
            },
        ),
        TestCase(
            name="CUDA runtime error detected",
            config={
                "log_line": "RuntimeError: CUDA error: device-side assert triggered",
                "expected_category": "CUDA_ERROR",
            },
        ),
        TestCase(
            name="missing module detected",
            config={
                "log_line": "ModuleNotFoundError: No module named 'torchtune'",
                "expected_category": "MISSING_MODULE",
            },
        ),
        TestCase(
            name="import error detected",
            config={
                "log_line": "ImportError: cannot import name 'Foo'",
                "expected_category": "IMPORT_ERROR",
            },
        ),
        TestCase(
            name="file not found detected",
            config={
                "log_line": "FileNotFoundError: [Errno 2] No such file",
                "expected_category": "FILE_NOT_FOUND",
            },
        ),
        TestCase(
            name="torch OOM detected",
            config={
                "log_line": "torch.cuda.OutOfMemoryError: allocator",
                "expected_category": "OOM",
            },
        ),
        TestCase(
            name="network connection error detected",
            config={
                "log_line": "ConnectionError: HTTPSConnectionPool(host='huggingface.co')",
                "expected_category": "NETWORK_ERROR",
            },
        ),
        TestCase(
            name="python traceback detected",
            config={
                "log_line": "Traceback (most recent call last):\n  File 'train.py', line 42",
                "expected_category": "PYTHON_EXCEPTION",
            },
        ),
    ],
)
def test_failure_pattern_matches(test_case):
    log_line = test_case.config["log_line"]
    expected = test_case.config["expected_category"]
    matched = False
    for pattern, category, hint in FAILURE_PATTERNS:
        if pattern.search(log_line):
            assert category == expected
            assert len(hint) > 0
            matched = True
            break
    assert matched, f"No pattern matched: {log_line}"


def test_normal_log_not_matched():
    normal = "Epoch 1/10: loss=2.34, lr=0.001"
    for pattern, _category, _hint in FAILURE_PATTERNS:
        assert not pattern.search(normal)
    assert extract_failure_hint("Training completed successfully. Epoch 5/5 finished.") is None


def test_extract_failure_hint_suggestion_text():
    cuda = extract_failure_hint("RuntimeError: CUDA error: device-side assert triggered")
    assert cuda is not None
    assert "GPU driver compatibility" in cuda["suggestion"]

    import_err = extract_failure_hint("ImportError: cannot import name 'AutoModel'")
    assert import_err is not None
    assert "package versions" in import_err["suggestion"]

    missing = extract_failure_hint("FileNotFoundError: [Errno 2] No such file")
    assert missing is not None
    assert "dataset/model paths" in missing["suggestion"]

    network = extract_failure_hint("ConnectionRefused: could not connect to master")
    assert network is not None
    assert network["category"] == "NETWORK_ERROR"
    assert "network policies" in network["suggestion"]


# ─── Pod fixtures ─────────────────────────────────────────


def _make_pod(labels=None):
    return SimpleNamespace(metadata=SimpleNamespace(labels=labels))


def _trainjob_pod(job: str, role: str, index: int | None = None, name: str | None = None):
    """Pod labelled the way a Trainer v2 JobSet labels it.

    All ``node`` pods belong to one ReplicatedJob, so ``jobset.sigs.k8s.io/job-index`` is
    always 0; the node number is the Job completion index.
    """
    labels = {
        trainer_constants.JOBSET_NAME_LABEL: job,
        trainer_constants.JOBSET_RJOB_NAME_LABEL: role,
        "jobset.sigs.k8s.io/job-index": "0",
    }
    if index is not None:
        labels[trainer_constants.JOB_INDEX_LABEL] = str(index)
    pod = _make_pod(labels)
    pod.metadata.name = name or f"{job}-{role}-0-{index if index is not None else 0}"
    return pod


# ─── get_training_logs (tool-level) ──────────────────────────────────────

PATCH_CLIENT = "kubeflow_mcp.trainer.api.monitoring.get_trainer_client_for_namespace"
PATCH_NS_CHECK = "kubeflow_mcp.trainer.api.monitoring.check_namespace_allowed"
PATCH_EFF_NS = "kubeflow_mcp.trainer.api.monitoring.get_trainer_effective_namespace"
PATCH_CORE_V1 = "kubeflow_mcp.trainer.api.monitoring.get_core_v1_api"
PATCH_VALIDATE_NAME = "kubeflow_mcp.trainer.api.monitoring.validate_k8s_name"


def _make_mock_client(**method_returns):
    client = MagicMock()
    for method, value in method_returns.items():
        if isinstance(value, Exception):
            getattr(client, method).side_effect = value
        else:
            getattr(client, method).return_value = value
    return client


def _job_for_pods(pods: list[object]) -> SimpleNamespace:
    steps = []
    for pod in pods:
        labels = pod.metadata.labels
        role = labels[trainer_constants.JOBSET_RJOB_NAME_LABEL]
        index = labels.get(trainer_constants.JOB_INDEX_LABEL)
        name = f"{role}-{index}" if role in ("node", "launcher") else role
        steps.append(SimpleNamespace(name=name, pod_name=pod.metadata.name, status="Running"))
    return SimpleNamespace(steps=steps)


class TestGetTrainingLogs:
    @pytest.mark.parametrize(
        "role,step", [("node", "node-0"), ("model-initializer", "model-initializer")]
    )
    @pytest.mark.parametrize("newest_first", [False, True])
    @pytest.mark.parametrize("selected_name", ["old-pod", "new-pod"])
    @pytest.mark.parametrize(
        "selected_previous_logs", ["current crash", "", RuntimeError("no previous container")]
    )
    def test_fallback_reads_only_sdk_selected_pod(
        self,
        role: str,
        step: str,
        newest_first: bool,
        selected_name: str,
        selected_previous_logs: str | Exception,
    ) -> None:
        old = _trainjob_pod("my-job", role, index=0, name="old-pod")
        new = _trainjob_pod("my-job", role, index=0, name="new-pod")
        old.metadata.creation_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        new.metadata.creation_timestamp = datetime(2026, 1, 2, tzinfo=timezone.utc)
        pods = [new, old] if newest_first else [old, new]
        api = MagicMock()
        api.list_namespaced_pod.return_value = SimpleNamespace(items=pods)

        def read_log(*, name: str, **kwargs: object) -> str:
            if name != selected_name:
                return "CUDA out of memory: unselected failure"
            if isinstance(selected_previous_logs, Exception):
                raise selected_previous_logs
            return selected_previous_logs

        api.read_namespaced_pod_log.side_effect = read_log
        client = _make_mock_client(
            get_job_logs=[],
            get_job=_job_for_pods([old if selected_name == "old-pod" else new]),
        )
        with (
            patch(PATCH_CLIENT, return_value=client),
            patch(PATCH_NS_CHECK, return_value=None),
            patch(PATCH_EFF_NS, return_value="default"),
            patch(PATCH_CORE_V1, return_value=api),
        ):
            result = get_training_logs("my-job", step=step)

        assert result["success"] is True
        expected = selected_previous_logs if isinstance(selected_previous_logs, str) else ""
        assert result["data"]["logs"] == expected
        assert "failure_hint" not in result["data"]
        client.get_job.assert_called_once_with(name="my-job")
        api.list_namespaced_pod.assert_not_called()
        api.read_namespaced_pod_log.assert_called_once_with(
            name=selected_name,
            namespace="default",
            container=role,
            previous=True,
            tail_lines=MAX_LOG_LINES,
        )

    @pytest.mark.parametrize("since_line", [None, 0])
    @pytest.mark.parametrize("pods_present", [False, True])
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="workloads")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_missing_pods_are_distinguished_from_empty_output(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, pods_present, since_line
    ):
        mock_client_fn.return_value = _make_mock_client(
            get_job_logs=[], get_job=SimpleNamespace(steps=[])
        )
        mock_v1_fn.return_value.list_namespaced_pod.return_value = SimpleNamespace(
            items=[_trainjob_pod("job", "node", index=0)] if pods_present else []
        )
        mock_v1_fn.return_value.read_namespaced_pod_log.return_value = ""
        result = get_training_logs("job", since_line=since_line)
        assert result["success"] is True
        data = result["data"]
        assert data["logs"] == ""
        assert data["lines"] == 0
        if pods_present:
            assert "next_steps" not in data
        else:
            assert "Empty logs do not prove" in data["next_steps"][0]
        if since_line is not None:
            assert data["next_offset"] == 0
            assert data["total_lines"] == 0

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_success(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(
            get_job_logs=["epoch 1/3 loss=0.5", "epoch 2/3 loss=0.3", "epoch 3/3 loss=0.1"]
        )
        result = get_training_logs("my-job", step="node-0")
        assert result["success"] is True
        assert result["data"]["job"] == "my-job"
        assert result["data"]["step"] == "node-0"
        assert "epoch 1/3" in result["data"]["logs"]
        assert result["data"]["lines"] >= 3

    @patch(PATCH_EFF_NS, side_effect=RuntimeError("kubeconfig missing"))
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_empty_logs_report_zero_lines(self, mock_client_fn, _ns, _eff_ns):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])

        result = get_training_logs("empty-job")

        assert result["success"] is True
        assert result["data"]["logs"] == ""
        assert result["data"]["lines"] == 0

    @patch(PATCH_NS_CHECK, return_value=None)
    def test_follow_true_returns_early(self, _ns):
        result = get_training_logs("my-job", follow=True)
        assert result["success"] is True
        assert "Streaming not supported" in result["data"]["logs"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_failure_hint_injected(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(
            get_job_logs=["RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB"]
        )
        result = get_training_logs("oom-job")
        assert result["success"] is True
        assert result["data"]["failure_hint"]["category"] == "OOM"
        assert len(result["data"]["next_steps"]) == 2

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_log_truncation(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(MAX_LOG_LINES + 500)]
        mock_client_fn.return_value = _make_mock_client(get_job_logs=lines)
        result = get_training_logs("big-job")
        assert result["success"] is True
        assert "line 499" not in result["data"]["logs"]
        assert f"line {MAX_LOG_LINES + 499}" in result["data"]["logs"]
        assert result["data"]["lines"] == MAX_LOG_LINES

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_failure_at_end_survives_char_truncation(self, mock_client_fn, _ns):
        lines = [f"[{i:05d}] downloading shard {i}" for i in range(900)]
        lines.append("torch.cuda.OutOfMemoryError: CUDA out of memory")
        mock_client_fn.return_value = _make_mock_client(get_job_logs=lines)
        result = get_training_logs("oom-at-end-job")
        assert result["success"] is True
        assert result["data"]["failure_hint"]["category"] == "OOM"
        assert "OutOfMemoryError" in result["data"]["logs"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_log_truncation_with_generator(self, mock_client_fn, _ns):
        def _log_generator():
            for i in range(MAX_LOG_LINES + 500):
                yield f"g{i}"

        mock_client_fn.return_value = _make_mock_client(get_job_logs=_log_generator())
        result = get_training_logs("big-generator-job")
        assert result["success"] is True
        assert "g499\n" not in result["data"]["logs"]
        assert f"g{MAX_LOG_LINES + 499}" in result["data"]["logs"]
        assert result["data"]["lines"] == MAX_LOG_LINES

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_tail_mode_custom_max_lines(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(200)]
        mock_client_fn.return_value = _make_mock_client(get_job_logs=lines)
        result = get_training_logs("my-job", max_lines=50)
        assert result["success"] is True
        assert result["data"]["lines"] == 50
        assert "line 149" not in result["data"]["logs"]
        assert "line 150" in result["data"]["logs"]
        assert "line 199" in result["data"]["logs"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_tail_mode_max_lines_clamping(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(1500)]
        mock_client_fn.return_value = _make_mock_client(get_job_logs=lines)

        result_large = get_training_logs("my-job", max_lines=2000)
        assert result_large["success"] is True
        assert result_large["data"]["lines"] == 1000

        result_zero = get_training_logs("my-job", max_lines=0)
        assert result_zero["success"] is True
        assert result_zero["data"]["lines"] == 1

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_not_found_error(self, mock_client_fn, _ns):
        from kubernetes.client.exceptions import ApiException

        mock_client_fn.return_value = _make_mock_client(
            get_job_logs=ApiException(status=404, reason="Not Found")
        )
        result = get_training_logs("missing-job")
        assert result["success"] is False
        assert result["error_code"] == "RESOURCE_NOT_FOUND"
        assert "missing-job" in result["error"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_generic_sdk_error(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(
            get_job_logs=RuntimeError("connection reset")
        )
        result = get_training_logs("err-job")
        assert result["success"] is False
        assert result["error_code"] == "SDK_ERROR"

    @patch(PATCH_NS_CHECK)
    def test_namespace_denied(self, mock_ns_check):
        from kubeflow_mcp.common.types import ToolError as ToolErrorModel

        mock_ns_check.return_value = ToolErrorModel(
            error="namespace blocked", error_code="PERMISSION_DENIED"
        )
        result = get_training_logs("my-job", namespace="forbidden-ns")
        assert result["success"] is False
        assert result["error_code"] == "PERMISSION_DENIED"

    @patch(PATCH_VALIDATE_NAME, return_value=None)
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="default")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_to_previous_pod_logs(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, _validate
    ):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])
        pod = _trainjob_pod("crash-job", "node", index=0, name="crash-job-node-0-0")
        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = SimpleNamespace(items=[pod])
        mock_client_fn.return_value.get_job.return_value = _job_for_pods([pod])
        mock_v1.read_namespaced_pod_log.return_value = "previous crash output"
        mock_v1_fn.return_value = mock_v1
        result = get_training_logs("crash-job", step="node-0")
        assert result["success"] is True
        assert "previous crash output" in result["data"]["logs"]
        mock_v1.list_namespaced_pod.assert_not_called()
        mock_v1.read_namespaced_pod_log.assert_called_once_with(
            name="crash-job-node-0-0",
            namespace="default",
            container="node",
            previous=True,
            tail_lines=MAX_LOG_LINES,
        )

    @patch(PATCH_VALIDATE_NAME, return_value=None)
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="default")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_reads_only_the_requested_node(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, _validate
    ):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])
        pods = [_trainjob_pod("crash-job", "node", index=i) for i in range(3)]
        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = SimpleNamespace(items=pods)
        mock_client_fn.return_value.get_job.return_value = _job_for_pods(pods)
        mock_v1.read_namespaced_pod_log.return_value = "node-1 crash output"
        mock_v1_fn.return_value = mock_v1
        result = get_training_logs("crash-job", step="node-1")
        assert result["success"] is True
        assert result["data"]["logs"] == "node-1 crash output"
        mock_v1.read_namespaced_pod_log.assert_called_once_with(
            name="crash-job-node-0-1",
            namespace="default",
            container="node",
            previous=True,
            tail_lines=MAX_LOG_LINES,
        )

    @patch(PATCH_VALIDATE_NAME, return_value=None)
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="default")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_reads_initializer_container(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, _validate
    ):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])
        pod = _trainjob_pod("crash-job", "model-initializer", name="crash-job-model-init")
        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = SimpleNamespace(items=[pod])
        mock_client_fn.return_value.get_job.return_value = _job_for_pods([pod])
        mock_v1.read_namespaced_pod_log.return_value = "download failed"
        mock_v1_fn.return_value = mock_v1
        result = get_training_logs("crash-job", step="model-initializer")
        assert result["data"]["logs"] == "download failed"
        mock_v1.read_namespaced_pod_log.assert_called_once_with(
            name="crash-job-model-init",
            namespace="default",
            container="model-initializer",
            previous=True,
            tail_lines=MAX_LOG_LINES,
        )

    @pytest.mark.parametrize("cursor", [False, True])
    @pytest.mark.parametrize(
        ("status", "message", "expected_missing"),
        [
            (400, "missing-json", True),
            (400, "missing-plain", True),
            (400, "ambiguous", False),
            (403, "missing-json", False),
            (404, "pod gone", False),
            (500, "upstream error", False),
            (None, "transport error", False),
        ],
    )
    def test_previous_log_errors_distinguish_missing_container(
        self,
        cursor: bool,
        status: int | None,
        message: str,
        expected_missing: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        pod = _trainjob_pod("crash-job", "node", index=0, name="selected-pod")
        api = MagicMock()
        client = _make_mock_client(get_job_logs=[], get_job=_job_for_pods([pod]))
        private_detail = "private-response-marker"
        missing = 'previous terminated container "node" in pod "selected-pod" not found'
        if message == "missing-plain":
            body = missing + "\n"
        else:
            detail = {
                "missing-json": missing,
                "ambiguous": f"proxy failed while checking: {missing}",
            }.get(message, message)
            body = json.dumps({"kind": "Status", "message": detail, "detail": private_detail})
        if status is None:
            error = OSError(f"read timed out: {private_detail}")
        else:
            error = ApiException(
                http_resp=SimpleNamespace(
                    status=status,
                    reason="Bad Request" if status == 400 else private_detail,
                    data=body.encode() if cursor else body,
                    getheaders=lambda: {"X-Private": private_detail},
                )
            )
        api.read_namespaced_pod_log.side_effect = (
            [HTTPResponse(body=BytesIO(b""), preload_content=False), error] if cursor else error
        )
        with (
            patch(PATCH_CLIENT, return_value=client),
            patch(PATCH_NS_CHECK, return_value=None),
            patch(PATCH_EFF_NS, return_value="default"),
            patch(PATCH_CORE_V1, return_value=api),
            caplog.at_level(logging.DEBUG, logger=monitoring.__name__),
        ):
            result = get_training_logs("crash-job", since_line=0 if cursor else None)

        assert result["success"] is True
        assert result["data"]["logs"] == ""
        if cursor:
            assert result["data"]["total_lines"] == result["data"]["next_offset"] == 0
        calls = api.read_namespaced_pod_log.call_args_list
        assert [(c.kwargs["name"], c.kwargs.get("previous", False)) for c in calls] == (
            [("selected-pod", False), ("selected-pod", True)]
            if cursor
            else [("selected-pod", True)]
        )
        client.get_job.assert_called_once_with(name="crash-job")
        api.list_namespaced_pod.assert_not_called()
        if expected_missing:
            assert "next_steps" not in result["data"]
            assert not caplog.records
        else:
            (hint,) = result["data"]["next_steps"]
            assert any(record.levelno == logging.WARNING for record in caplog.records)
            assert "pod log availability could not be verified" in hint
            assert "Check namespace permissions and get_training_events" in hint
        assert private_detail not in json.dumps(result)
        assert private_detail not in caplog.text

    @patch(PATCH_CLIENT)
    def test_invalid_name_rejected_before_sdk_call(self, mock_client_fn):
        result = get_training_logs("bad..name", step="node-0")
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()

    @patch(PATCH_VALIDATE_NAME, return_value=None)
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="default")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_skips_non_matching_pods(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, _validate
    ):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])
        non_matching = _trainjob_pod("my-job", "dataset-initializer", name="job-dataset-init")
        matching = _trainjob_pod("my-job", "node", index=0, name="job-node-0-0")
        mock_v1 = MagicMock()
        mock_v1.list_namespaced_pod.return_value = SimpleNamespace(items=[non_matching, matching])
        mock_client_fn.return_value.get_job.return_value = _job_for_pods([non_matching, matching])
        mock_v1.read_namespaced_pod_log.return_value = "recovered logs"
        mock_v1_fn.return_value = mock_v1
        result = get_training_logs("my-job", step="node-0")
        assert result["success"] is True
        assert "recovered logs" in result["data"]["logs"]
        mock_v1.read_namespaced_pod_log.assert_called_once()

    @patch(PATCH_EFF_NS, side_effect=RuntimeError("kubeconfig missing"))
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_outer_error_is_swallowed(self, mock_client_fn, _ns, _eff_ns):
        mock_client_fn.return_value = _make_mock_client(get_job_logs=[])
        result = get_training_logs("crash-job", step="node-0")
        assert result["success"] is True
        assert result["data"]["logs"] == ""


# ─── get_training_logs cursor mode ──────────────────────────────────────


class TestGetTrainingLogsCursor:
    @pytest.fixture(autouse=True)
    def cursor_api(self):
        with (
            patch(PATCH_CORE_V1) as core,
            patch(PATCH_EFF_NS, return_value="default"),
        ):
            self.core = core.return_value
            yield

    def _set_logs(self, mock_client_fn, lines):
        client = MagicMock()
        client.get_job.return_value = SimpleNamespace(
            steps=[SimpleNamespace(name="node-0", pod_name="job-node-0", status="Running")]
        )
        client.get_job_logs.side_effect = AssertionError("SDK eagerly loads logs")
        mock_client_fn.return_value = client
        self.core.read_namespaced_pod_log.side_effect = lambda **kwargs: HTTPResponse(
            body=BytesIO("\n".join(lines).encode()), preload_content=False
        )
        return client

    @pytest.mark.parametrize(
        ("previous_body", "expect_error"),
        [
            (b"", False),
            (b"crash\n", True),
            (b"x" * 9, True),
        ],
    )
    @pytest.mark.parametrize("selected_pod", ["old-pod", "new-pod"])
    @patch("kubeflow_mcp.trainer.api.monitoring.MAX_LOG_BUFFER_BYTES", 8)
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_fallback_reads_only_sdk_selected_pod(
        self,
        mock_client_fn: MagicMock,
        _ns: MagicMock,
        selected_pod: str,
        previous_body: bytes,
        expect_error: bool,
    ) -> None:
        step = SimpleNamespace(name="node-0", pod_name=selected_pod, status="Running")
        mock_client_fn.return_value = _make_mock_client(get_job=SimpleNamespace(steps=[step]))
        old = _trainjob_pod("my-job", "node", index=0, name="old-pod")
        new = _trainjob_pod("my-job", "node", index=0, name="new-pod")
        self.core.list_namespaced_pod.return_value = SimpleNamespace(items=[old, new])

        def read_log(**kwargs: object) -> HTTPResponse:
            body = (
                (previous_body if kwargs["name"] == selected_pod else b"other pod")
                if kwargs.get("previous")
                else b""
            )
            return HTTPResponse(body=BytesIO(body), preload_content=False)

        self.core.read_namespaced_pod_log.side_effect = read_log
        result = get_training_logs("my-job", step="node-0", since_line=0)

        assert result["success"] == (not expect_error)
        if expect_error:
            assert result["error_code"] == "VALIDATION_ERROR"
            assert "cursor mode unavailable" in result["error"]
        else:
            assert result["data"]["logs"] == ""
            assert result["data"]["total_lines"] == 0
        mock_client_fn.return_value.get_job.assert_called_once_with(name="my-job")
        self.core.list_namespaced_pod.assert_not_called()
        previous = [
            call.kwargs
            for call in self.core.read_namespaced_pod_log.call_args_list
            if call.kwargs.get("previous")
        ]
        assert len(previous) == 1
        assert previous[0]["name"] == selected_pod
        assert previous[0]["_preload_content"] is False

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_lines_past_1000_reachable(self, mock_client_fn, _ns):
        total = 1500
        lines = [f"log line {i}" for i in range(total)]
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=1100, max_lines=100)
        assert res["success"] is True
        assert res["data"]["lines"] == 100
        assert res["data"]["next_offset"] == 1200
        assert res["data"]["total_lines"] == 1500
        assert res["data"]["logs"] == "\n".join(lines[1100:1200])

        res_zero = get_training_logs("my-job", since_line=0, max_lines=10)
        assert res_zero["success"] is True
        assert res_zero["data"]["lines"] == 10
        assert res_zero["data"]["next_offset"] == 10
        assert res_zero["data"]["total_lines"] == 1500
        assert res_zero["data"]["logs"] == "\n".join(lines[0:10])

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_pagination_multi_step(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(500)]
        self._set_logs(mock_client_fn, lines)

        res1 = get_training_logs("my-job", since_line=0)
        assert res1["success"] is True
        assert res1["data"]["lines"] == 200
        assert res1["data"]["next_offset"] == 200
        assert res1["data"]["total_lines"] == 500
        assert res1["data"]["logs"] == "\n".join(lines[0:200])

        res2 = get_training_logs("my-job", since_line=res1["data"]["next_offset"])
        assert res2["success"] is True
        assert res2["data"]["lines"] == 200
        assert res2["data"]["next_offset"] == 400
        assert res2["data"]["total_lines"] == 500
        assert res2["data"]["logs"] == "\n".join(lines[200:400])

        res3 = get_training_logs("my-job", since_line=res2["data"]["next_offset"])
        assert res3["success"] is True
        assert res3["data"]["lines"] == 100
        assert res3["data"]["next_offset"] == 500
        assert res3["data"]["total_lines"] == 500
        assert res3["data"]["logs"] == "\n".join(lines[400:500])

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_at_eof(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(50)]
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=50)
        assert res["success"] is True
        assert res["data"]["lines"] == 0
        assert res["data"]["logs"] == ""
        assert res["data"]["next_offset"] == 50
        assert res["data"]["total_lines"] == 50
        assert "log_reset" not in res["data"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_log_reset(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(50)]
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=100)
        assert res["success"] is True
        assert res["data"]["lines"] == 0
        assert res["data"]["logs"] == ""
        assert res["data"]["next_offset"] == 0
        assert res["data"]["total_lines"] == 50
        assert res["data"]["log_reset"] is True

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_char_budget_stops_page(self, mock_client_fn, _ns):
        lines = ["x" * 1000 for _ in range(20)]
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=0, max_lines=20)
        assert res["success"] is True
        assert res["data"]["lines"] == 8
        assert res["data"]["next_offset"] == 8
        assert len(res["data"]["logs"].splitlines()) == 8
        assert len(res["data"]["logs"]) <= MAX_CURSOR_CHARS

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_long_line_crosses_budget_boundary_not_appended(self, mock_client_fn, _ns):
        lines = ["a" * 2000] * 4 + ["b" * 1500] + ["c" * 100]
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=0, max_lines=10)
        assert res["success"] is True
        assert res["data"]["lines"] == 4
        assert res["data"]["next_offset"] == 4
        assert len(res["data"]["logs"]) <= MAX_CURSOR_CHARS
        assert "b" not in res["data"]["logs"]

        res2 = get_training_logs("my-job", since_line=res["data"]["next_offset"], max_lines=10)
        assert res2["success"] is True
        assert res2["data"]["lines"] >= 1
        assert "b" * 1500 in res2["data"]["logs"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_line_truncation(self, mock_client_fn, _ns):
        long_line = "a" * (MAX_LINE_CHARS + 500)
        self._set_logs(mock_client_fn, [long_line])

        res = get_training_logs("my-job", since_line=0)
        assert res["success"] is True
        assert res["data"]["lines"] == 1
        assert res["data"]["logs"].endswith("...[truncated]")
        assert len(res["data"]["logs"]) == MAX_LINE_CHARS + len("...[truncated]")

    @patch(PATCH_NS_CHECK, return_value=None)
    def test_validation_errors(self, _ns):
        res1 = get_training_logs("my-job", since_line=-1)
        assert res1["success"] is False
        assert res1["error_code"] == "VALIDATION_ERROR"
        assert "since_line must be >= 0" in res1["error"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_max_lines_clamping(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(1500)]
        self._set_logs(mock_client_fn, lines)

        res_zero = get_training_logs("my-job", since_line=0, max_lines=0)
        assert res_zero["success"] is True
        assert res_zero["data"]["lines"] == 1

        res_neg = get_training_logs("my-job", since_line=0, max_lines=-10)
        assert res_neg["success"] is True
        assert res_neg["data"]["lines"] == 1

        res_large = get_training_logs("my-job", since_line=0, max_lines=2000)
        assert res_large["success"] is True
        assert res_large["data"]["lines"] == 1000

    @patch(PATCH_VALIDATE_NAME, return_value=None)
    @patch(PATCH_CORE_V1)
    @patch(PATCH_EFF_NS, return_value="default")
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_guard_fails_when_crash_logs_recovered(
        self, mock_client_fn, _ns, _eff_ns, mock_v1_fn, _validate
    ):
        pod = _trainjob_pod("crash-job", "node", index=0)
        mock_client_fn.return_value = _make_mock_client(get_job=_job_for_pods([pod]))
        mock_v1 = MagicMock()
        mock_v1.read_namespaced_pod_log.side_effect = [
            HTTPResponse(body=BytesIO(b""), preload_content=False),
            HTTPResponse(body=BytesIO(b"previous crash output"), preload_content=False),
        ]
        mock_v1_fn.return_value = mock_v1

        res = get_training_logs("crash-job", step="node-0", since_line=0)
        assert res["success"] is False
        assert res["error_code"] == "VALIDATION_ERROR"
        assert "cursor mode unavailable" in res["error"]
        assert "call without since_line" in res["error"]

    @patch(PATCH_EFF_NS, side_effect=RuntimeError("kubeconfig missing"))
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_fallback_guard_both_empty_returns_normal_empty(self, mock_client_fn, _ns, _eff_ns):
        mock_client_fn.return_value = _make_mock_client(get_job=SimpleNamespace(steps=[]))

        res = get_training_logs("empty-job", since_line=0)
        assert res["success"] is True
        assert res["data"]["logs"] == ""
        assert res["data"]["lines"] == 0
        assert res["data"]["next_offset"] == 0
        assert res["data"]["total_lines"] == 0

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_failure_hint_extracted_from_last_1000_lines(self, mock_client_fn, _ns):
        lines = [f"line {i}" for i in range(1200)]
        lines[50] = "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB"
        self._set_logs(mock_client_fn, lines)

        res = get_training_logs("my-job", since_line=0, max_lines=100)
        assert res["success"] is True
        assert "failure_hint" not in res["data"]

        lines[1150] = "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB"
        res_with_hint = get_training_logs("my-job", since_line=0, max_lines=100)
        assert res_with_hint["success"] is True
        assert "failure_hint" in res_with_hint["data"]
        assert res_with_hint["data"]["failure_hint"]["category"] == "OOM"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_mode_stops_at_max_log_buffer_lines_guardrail(self, mock_client_fn, _ns):
        self._set_logs(mock_client_fn, [f"line {i}" for i in range(15000)])

        res = get_training_logs("runaway-job", since_line=0, max_lines=100)
        assert res["success"] is True
        assert res["data"]["total_lines"] == MAX_LOG_BUFFER_LINES
        assert res["data"]["truncated_by_guardrail"] is True
        assert res["data"]["buffer_limit"] == MAX_LOG_BUFFER_LINES

        # Now test when since_line reaches the end of the buffer
        res_end = get_training_logs(
            "runaway-job",
            since_line=MAX_LOG_BUFFER_LINES - 50,
            max_lines=50,
        )
        assert res_end["success"] is True
        assert res_end["data"]["lines"] == 50
        assert res_end["data"]["next_offset"] == MAX_LOG_BUFFER_LINES
        assert "Log buffer cap reached" in res_end["data"]["next_steps"][0]

    @pytest.mark.parametrize("total", [9999, 10000, 10001])
    @pytest.mark.parametrize("offset", [9950, 10000, 10001, 20000])
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_cursor_guardrail_boundaries(self, mock_client_fn, _ns, total, offset):
        self._set_logs(mock_client_fn, ["x"] * total)
        data = get_training_logs("job", since_line=offset, max_lines=50)["data"]
        assert data["total_lines"] == min(total, MAX_LOG_BUFFER_LINES)
        if total > MAX_LOG_BUFFER_LINES:
            assert data["truncated_by_guardrail"] is True
            assert data["buffer_limit"] == MAX_LOG_BUFFER_LINES
            assert "log_reset" not in data
            assert data["next_offset"] == max(offset, MAX_LOG_BUFFER_LINES)
            assert data["stop_reason"] == "buffer_limit"
            assert any("Stop polling this cursor" in hint for hint in data["next_steps"])
        else:
            assert "truncated_by_guardrail" not in data
            assert "stop_reason" not in data
            assert data.get("log_reset", False) is (offset > total)

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_guardrail_survives_growth_and_preserves_failure_hint(self, mock_client_fn, _ns):
        lines = ["x"] * MAX_LOG_BUFFER_LINES + ["later"]
        lines[MAX_LOG_BUFFER_LINES - 1] = "RuntimeError: CUDA out of memory"
        self._set_logs(mock_client_fn, lines)
        for added in (0, 1000):
            lines.extend(["new"] * added)
            data = get_training_logs("job", since_line=MAX_LOG_BUFFER_LINES)["data"]
            assert data["next_offset"] == MAX_LOG_BUFFER_LINES
            assert "log_reset" not in data
            assert data["truncated_by_guardrail"] is True
            assert data["stop_reason"] == "buffer_limit"
            assert data["failure_hint"]["category"] == "OOM"
            assert any("Stop polling this cursor" in hint for hint in data["next_steps"])

    @patch("kubeflow_mcp.trainer.api.monitoring.MAX_LOG_BUFFER_BYTES", 8)
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_byte_guardrail_does_not_trigger_reset_or_crash_fallback(self, mock_client_fn, _ns):
        self._set_logs(mock_client_fn, ["x" * 100])
        data = get_training_logs("job", since_line=10)["data"]
        assert data["lines"] == 0
        assert data["total_lines"] == 0
        assert data["next_offset"] == 10
        assert data["buffer_limit_bytes"] == 8
        assert data["stop_reason"] == "buffer_limit"
        assert "log_reset" not in data
        self.core.list_namespaced_pod.assert_not_called()


# ─── get_training_events (tool-level) ────────────────────────────────────


class TestGetTrainingEvents:
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_success_with_events(self, mock_client_fn, _ns):
        from datetime import datetime, timezone

        event = SimpleNamespace(
            involved_object_kind="Pod",
            involved_object_name="my-job-node-0",
            reason="Scheduled",
            message="Successfully assigned",
            event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        mock_client_fn.return_value = _make_mock_client(get_job_events=[event])
        result = get_training_events("my-job")
        assert result["success"] is True
        assert result["data"]["job"] == "my-job"
        assert result["data"]["total"] == 1
        assert result["data"]["events"][0]["reason"] == "Scheduled"
        assert "2026" in result["data"]["events"][0]["event_time"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_event_missing_attributes(self, mock_client_fn, _ns):
        event = SimpleNamespace(reason="Pulled", message="Image pulled")
        mock_client_fn.return_value = _make_mock_client(get_job_events=[event])
        result = get_training_events("my-job")
        assert result["success"] is True
        parsed = result["data"]["events"][0]
        assert parsed["involved_object_kind"] == ""
        assert parsed["involved_object_name"] == ""
        assert parsed["event_time"] == ""

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_event_time_without_isoformat(self, mock_client_fn, _ns):
        event = SimpleNamespace(
            involved_object_kind="Pod",
            involved_object_name="pod-0",
            reason="Started",
            message="Started container",
            event_time="2026-01-01T00:00:00Z",
        )
        mock_client_fn.return_value = _make_mock_client(get_job_events=[event])
        result = get_training_events("my-job")
        assert result["data"]["events"][0]["event_time"] == "2026-01-01T00:00:00Z"

    @patch(PATCH_NS_CHECK, return_value=None)
    def test_limit_less_than_one(self, _ns):
        result = get_training_events("my-job", limit=0)
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_limit_capped_at_max(self, mock_client_fn, _ns):
        events = [
            SimpleNamespace(reason=f"r{i}", message=f"m{i}", event_time=None) for i in range(600)
        ]
        mock_client_fn.return_value = _make_mock_client(get_job_events=events)
        result = get_training_events("my-job", limit=1000)
        assert result["success"] is True
        assert len(result["data"]["events"]) == 500
        assert result["data"]["total"] == 600

    @pytest.mark.parametrize(
        ("event_count", "limit", "returned", "has_more"),
        [
            (3, 2, 2, True),  # truncated
            (2, 2, 2, False),  # limit == len(events)
            (2, 5, 2, False),  # limit > len(events)
            (0, 5, 0, False),  # empty result
        ],
    )
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_event_truncation_metadata(
        self, mock_client_fn, _ns, event_count, limit, returned, has_more
    ):
        events = [
            SimpleNamespace(reason=f"r{i}", message=f"m{i}", event_time=None)
            for i in range(event_count)
        ]
        mock_client_fn.return_value = _make_mock_client(get_job_events=events)

        result = get_training_events("my-job", limit=limit)

        assert result["data"]["total"] == event_count
        assert result["data"]["returned"] == returned
        assert result["data"]["has_more"] is has_more

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_limit_keeps_most_recent_events(self, mock_client_fn, _ns):
        # The SDK returns events oldest first; the newest one usually explains a failure.
        events = [
            SimpleNamespace(reason=f"r{i}", message=f"m{i}", event_time=None) for i in range(5)
        ]
        mock_client_fn.return_value = _make_mock_client(get_job_events=events)

        result = get_training_events("my-job", limit=2)

        assert [e["reason"] for e in result["data"]["events"]] == ["r3", "r4"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_sdk_error(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(
            get_job_events=RuntimeError("api unavailable")
        )
        result = get_training_events("err-job")
        assert result["success"] is False
        assert result["error_code"] == "SDK_ERROR"

    @patch(PATCH_NS_CHECK)
    def test_namespace_denied(self, mock_ns_check):
        from kubeflow_mcp.common.types import ToolError as ToolErrorModel

        mock_ns_check.return_value = ToolErrorModel(
            error="namespace blocked", error_code="PERMISSION_DENIED"
        )
        result = get_training_events("my-job", namespace="forbidden-ns")
        assert result["success"] is False
        assert result["error_code"] == "PERMISSION_DENIED"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_not_found_error(self, mock_client_fn, _ns):
        from kubernetes.client.exceptions import ApiException

        mock_client_fn.return_value = _make_mock_client(
            get_job_events=ApiException(status=404, reason="Not Found")
        )
        result = get_training_events("missing-job")
        assert result["success"] is False
        assert result["error_code"] == "RESOURCE_NOT_FOUND"
        assert "missing-job" in result["error"]

        wrapped = _audit_wrap(get_training_events)
        breaker = get_breaker("get_training_events")

        for _ in range(5):
            res = wrapped(name="missing-job")
            assert res["success"] is False
            assert res["error_code"] == "RESOURCE_NOT_FOUND"

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

        mock_client_fn.return_value = _make_mock_client(get_job_events=[])
        valid_res = wrapped(name="valid-job")
        assert valid_res["success"] is True

    @patch(PATCH_CLIENT)
    def test_invalid_name_rejected_before_sdk_call(self, mock_client_fn):
        result = get_training_events("bad..name")
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()


# ─── wait_for_training (tool-level) ──────────────────────────────────────


class TestWaitForTraining:
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    @patch("kubeflow_mcp.common.utils.get_custom_objects_api")
    def test_wait_recognizes_resumed_running_workers(self, mock_api_fn, mock_client_fn, _ns):
        job = SimpleNamespace(
            name="resumed-job",
            status="Created",
            num_nodes=2,
            steps=[SimpleNamespace(name=f"node-{i}", status="Running") for i in range(2)],
        )
        mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
            "spec": {"suspend": False},
            "status": {"conditions": [{"type": "Suspended", "status": "False"}]},
        }

        backend = MagicMock()
        backend.get_job.return_value = job
        mock_client_fn.return_value.wait_for_job_status.side_effect = lambda **kwargs: (
            KubernetesBackend.wait_for_job_status(backend, **kwargs)
        )
        result = wait_for_training("resumed-job", target_statuses="Running", namespace="workloads")
        assert result["data"]["status"] == "Running"
        assert result["data"]["reached"] is True

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_success(self, mock_client_fn, _ns):
        job = SimpleNamespace(status="Complete")
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=job)
        result = wait_for_training("my-job")
        assert result["success"] is True
        assert result["data"]["reached"] is True
        assert result["data"]["status"] == "Complete"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_timeout(self, mock_client_fn, _ns):
        client = MagicMock()
        client.wait_for_job_status.side_effect = TimeoutError("timed out")
        mock_client_fn.return_value = client
        result = wait_for_training("my-job", timeout_seconds=10)
        assert result["success"] is True
        assert result["data"]["reached"] is False
        assert "Timeout" in result["data"]["message"]

    @patch(PATCH_NS_CHECK, return_value=None)
    def test_timeout_seconds_less_than_one(self, _ns):
        result = wait_for_training("my-job", timeout_seconds=0)
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"

    @patch(PATCH_NS_CHECK, return_value=None)
    def test_polling_interval_less_than_min(self, _ns):
        result = wait_for_training("my-job", polling_interval=0)
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_succeeded_alias(self, mock_client_fn, _ns):
        job = SimpleNamespace(status="Complete")
        client = MagicMock()
        client.wait_for_job_status.return_value = job
        mock_client_fn.return_value = client
        wait_for_training("my-job", target_statuses="Succeeded")
        call_kwargs = client.wait_for_job_status.call_args
        assert "Complete" in call_kwargs.kwargs["status"]

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_target_statuses_list(self, mock_client_fn, _ns):
        job = SimpleNamespace(status="Failed")
        client = MagicMock()
        client.wait_for_job_status.return_value = job
        mock_client_fn.return_value = client
        result = wait_for_training("my-job", target_statuses=["Complete", "Failed"])
        assert result["success"] is True
        call_kwargs = client.wait_for_job_status.call_args
        assert call_kwargs.kwargs["status"] == {"Complete", "Failed"}

    @pytest.mark.parametrize(
        "target_statuses",
        ["INVALID_STATUS", "Suspended", ["Complete", "INVALID_STATUS"]],
    )
    @patch(PATCH_CLIENT)
    def test_invalid_target_status_rejected_before_sdk_call(self, mock_client_fn, target_statuses):
        result = wait_for_training("my-job", target_statuses=target_statuses)

        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()

    @patch(PATCH_CLIENT)
    def test_empty_target_statuses_rejected_before_sdk_call(self, mock_client_fn):
        result = wait_for_training("my-job", target_statuses=[])

        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()

    @pytest.mark.parametrize("target_statuses", [123, ["Complete", 123], ("Complete",)])
    @patch(PATCH_CLIENT)
    def test_malformed_target_statuses_rejected_before_sdk_call(
        self, mock_client_fn, target_statuses
    ):
        result = wait_for_training("my-job", target_statuses=target_statuses)

        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_generic_sdk_error(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=RuntimeError("broken"))
        result = wait_for_training("err-job")
        assert result["success"] is False
        assert result["error_code"] == "SDK_ERROR"

        mock_client_fn.return_value = _make_mock_client(
            wait_for_job_status=RuntimeError("Cluster condition is Failed")
        )
        res_unrelated = wait_for_training("err-job")
        assert res_unrelated["success"] is False
        assert res_unrelated["error_code"] == "SDK_ERROR"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_job_without_status_attribute(self, mock_client_fn, _ns):
        job = SimpleNamespace()
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=job)
        result = wait_for_training("my-job")
        assert result["success"] is True
        assert result["data"]["status"] == "Unknown"
        assert result["data"]["reached"] is True

    @staticmethod
    def _sdk_like_wait(*statuses_seen, final=None):
        """Mimic the SDK loop: run the callbacks on each poll, then return ``final``."""

        def wait_for_job_status(name, status, timeout, polling_interval, callbacks=None):
            for seen in statuses_seen:
                for callback in callbacks or []:
                    callback(SimpleNamespace(status=seen))
            if final is None:
                raise TimeoutError("timed out")
            return SimpleNamespace(status=final)

        return wait_for_job_status

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_stops_early_when_job_is_already_complete(self, mock_client_fn, _ns):
        """Waiting for Running on a finished job must not run into the timeout."""
        client = MagicMock()
        client.wait_for_job_status.side_effect = self._sdk_like_wait("Complete", final=None)
        mock_client_fn.return_value = client

        result = wait_for_training("my-job", target_statuses="Running", timeout_seconds=600)

        assert result["success"] is True
        assert result["data"] == {
            "job": "my-job",
            "status": "Complete",
            "reached": False,
            "message": "Job is already 'Complete' and will not reach 'Running'",
            "hint": "Use get_training_logs to read its output",
        }

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_keeps_waiting_through_non_terminal_statuses(self, mock_client_fn, _ns):
        client = MagicMock()
        client.wait_for_job_status.side_effect = self._sdk_like_wait(
            "Created", "Created", final="Running"
        )
        mock_client_fn.return_value = client

        result = wait_for_training("my-job", target_statuses="Running")

        assert result["data"]["reached"] is True
        assert result["data"]["status"] == "Running"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_complete_is_not_an_early_stop_when_it_is_a_target(self, mock_client_fn, _ns):
        client = MagicMock()
        client.wait_for_job_status.side_effect = self._sdk_like_wait("Complete", final="Complete")
        mock_client_fn.return_value = client

        result = wait_for_training("my-job", target_statuses=["Running", "Complete"])

        assert result["data"]["reached"] is True
        assert result["data"]["status"] == "Complete"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_early_stop_works_with_the_real_sdk_poll_loop(self, mock_client_fn, _ns):
        """Run the SDK's own wait loop (get_job stubbed) so the callback contract is checked."""
        from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend

        backend = SimpleNamespace(get_job=lambda name: SimpleNamespace(status="Complete"))
        client = MagicMock()
        client.wait_for_job_status.side_effect = lambda **kwargs: (
            KubernetesBackend.wait_for_job_status(backend, **kwargs)
        )
        mock_client_fn.return_value = client

        with patch("kubeflow.trainer.backends.kubernetes.backend.time.sleep") as sleep:
            result = wait_for_training("my-job", target_statuses="Running", timeout_seconds=600)

        assert result["data"]["status"] == "Complete"
        assert result["data"]["reached"] is False
        sleep.assert_not_called()

    @pytest.mark.parametrize("observed_status", ["Running", "Complete"])
    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_reconciles_status_before_sdk_target_and_completion_checks(
        self, mock_client_fn, _ns, observed_status: str
    ) -> None:
        """A resumed job can reach a target or complete before the SDK recognizes it."""
        from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend

        backend = SimpleNamespace(get_job=lambda name: SimpleNamespace(status="Created"))
        mock_client_fn.return_value.wait_for_job_status.side_effect = lambda **kwargs: (
            KubernetesBackend.wait_for_job_status(backend, **kwargs)
        )
        with (
            patch(
                "kubeflow_mcp.trainer.api.monitoring.get_training_job_status",
                return_value=observed_status,
            ),
            patch(
                "kubeflow.trainer.backends.kubernetes.backend.time.sleep",
                side_effect=AssertionError("A reconciled status must finish on the first poll"),
            ) as sleep,
        ):
            result = wait_for_training(
                "resumed-job", target_statuses="Running", timeout_seconds=2, polling_interval=1
            )
        assert result["data"]["status"] == observed_status
        assert result["data"]["reached"] is (observed_status == "Running")
        sleep.assert_not_called()

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_passes_a_status_callback_to_the_sdk(self, mock_client_fn, _ns):
        client = MagicMock()
        client.wait_for_job_status.return_value = SimpleNamespace(status="Complete")
        mock_client_fn.return_value = client

        wait_for_training("my-job")

        callbacks = client.wait_for_job_status.call_args.kwargs["callbacks"]
        assert len(callbacks) == 1 and callable(callbacks[0])

    @patch(PATCH_NS_CHECK)
    def test_namespace_denied(self, mock_ns_check):
        from kubeflow_mcp.common.types import ToolError as ToolErrorModel

        mock_ns_check.return_value = ToolErrorModel(
            error="namespace blocked", error_code="PERMISSION_DENIED"
        )
        result = wait_for_training("my-job", namespace="forbidden-ns")
        assert result["success"] is False
        assert result["error_code"] == "PERMISSION_DENIED"

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_not_found_error(self, mock_client_fn, _ns):
        from kubernetes.client.exceptions import ApiException

        mock_client_fn.return_value = _make_mock_client(
            wait_for_job_status=ApiException(status=404, reason="Not Found")
        )
        result = wait_for_training("missing-job")
        assert result["success"] is False
        assert result["error_code"] == "RESOURCE_NOT_FOUND"
        assert "missing-job" in result["error"]

        wrapped_404 = RuntimeError("wrapped error")
        wrapped_404.__cause__ = ApiException(status=404, reason="Not Found")
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=wrapped_404)
        result_wrapped = wait_for_training("missing-job")
        assert result_wrapped["success"] is False
        assert result_wrapped["error_code"] == "RESOURCE_NOT_FOUND"

        wrapped = _audit_wrap(wait_for_training)
        breaker = get_breaker("wait_for_training")

        for _ in range(5):
            res = wrapped(name="missing-job")
            assert res["success"] is False
            assert res["error_code"] == "RESOURCE_NOT_FOUND"

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

        job = SimpleNamespace(status="Complete")
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=job)
        valid_res = wrapped(name="valid-job")
        assert valid_res["success"] is True

    @patch(PATCH_CLIENT)
    def test_invalid_name_rejected_before_sdk_call(self, mock_client_fn):
        result = wait_for_training("bad..name")
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        mock_client_fn.assert_not_called()

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_failed_trainjob_does_not_trip_circuit_breaker(self, mock_client_fn, _ns):
        mock_client_fn.return_value = _make_mock_client(
            wait_for_job_status=RuntimeError("TrainJob failed-job is Failed")
        )
        result = wait_for_training("failed-job")
        assert result["success"] is True
        assert result["data"]["status"] == "Failed"
        assert result["data"]["reached"] is False
        assert "TrainJob failed-job is Failed" in result["data"]["message"]

        wrapped = _audit_wrap(wait_for_training)
        breaker = get_breaker("wait_for_training")

        for _ in range(5):
            res = wrapped(name="failed-job")
            assert res["success"] is True
            assert res["data"]["reached"] is False
            assert res["data"]["status"] == "Failed"

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

        job = SimpleNamespace(status="Complete")
        mock_client_fn.return_value = _make_mock_client(wait_for_job_status=job)
        valid_res = wrapped(name="valid-job")
        assert valid_res["success"] is True

    @patch(PATCH_NS_CHECK, return_value=None)
    @patch(PATCH_CLIENT)
    def test_polling_interval_gte_timeout_rejected_before_sdk(self, mock_client_fn, _ns):
        res = wait_for_training("my-job", timeout_seconds=5, polling_interval=10)
        assert res["success"] is False
        assert res["error_code"] == "VALIDATION_ERROR"
        assert "polling_interval must be strictly less than timeout_seconds" in res["error"]
        mock_client_fn.assert_not_called()

        res_clamped = wait_for_training("my-job", timeout_seconds=5000, polling_interval=3800)
        assert res_clamped["success"] is False
        assert res_clamped["error_code"] == "VALIDATION_ERROR"
        assert "polling_interval must be strictly less than timeout_seconds" in res_clamped["error"]
        mock_client_fn.assert_not_called()


@pytest.mark.parametrize("phase", ["Running", "Pending"])
@pytest.mark.parametrize("newest_first", [False, True])
@pytest.mark.parametrize("selected_has_previous", [False, True])
@pytest.mark.parametrize("cursor", [False, True])
def test_crash_fallback_matches_sdk_replacement_selection(
    newest_first: bool, selected_has_previous: bool, cursor: bool, phase: str
) -> None:
    """Run SDK discovery/log reading with real pod models and mocked API I/O."""
    from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
    from kubernetes.client import (
        V1Container,
        V1ObjectMeta,
        V1Pod,
        V1PodList,
        V1PodSpec,
        V1PodStatus,
    )

    pods = [
        V1Pod(
            metadata=V1ObjectMeta(
                name=name,
                creation_timestamp=datetime(2026, 1, day, tzinfo=timezone.utc),
                labels={
                    trainer_constants.JOBSET_RJOB_NAME_LABEL: "node",
                    trainer_constants.JOB_INDEX_LABEL: "0",
                },
            ),
            spec=V1PodSpec(containers=[V1Container(name="node")]),
            status=V1PodStatus(phase=phase),
        )
        for name, day in [("old-pod", 1), ("new-pod", 2)]
    ]
    pod_list = V1PodList(items=list(reversed(pods)) if newest_first else pods)
    api = MagicMock()

    def list_pods(*args: object, **kwargs: object) -> object:
        return (
            SimpleNamespace(get=lambda timeout: pod_list) if kwargs.get("async_req") else pod_list
        )

    def read_log(*, name: str, previous: bool = False, **kwargs: object) -> str | HTTPResponse:
        if phase == "Pending" and previous and name == selected and not selected_has_previous:
            error = ApiException(status=400, reason="Bad Request")
            error.body = json.dumps(
                {"message": f'previous terminated container "node" in pod "{name}" not found'}
            )
            raise error
        logs = f"{name} crash" if previous and (selected_has_previous or name != selected) else ""
        if kwargs.get("_preload_content") is False:
            return HTTPResponse(body=BytesIO(logs.encode()), preload_content=False)
        return logs

    api.list_namespaced_pod.side_effect = list_pods
    api.read_namespaced_pod_log.side_effect = read_log
    # Skip kubeconfig and control-plane verification; use real SDK methods below.
    backend = KubernetesBackend.__new__(KubernetesBackend)
    backend.namespace = "default"
    backend.core_api = api
    backend.custom_api = MagicMock()
    backend.custom_api.get_namespaced_custom_object.return_value.get.return_value = {
        "metadata": {
            "name": "my-job",
            "namespace": "default",
            "creationTimestamp": "2026-01-01T00:00:00Z",
        },
        "spec": {"runtimeRef": {"name": "runtime"}},
    }
    runtime = SimpleNamespace(trainer=SimpleNamespace(command=["torchrun"], num_nodes=1))
    with (
        patch.object(backend, "get_runtime", return_value=runtime),
        patch(PATCH_CLIENT, return_value=backend),
        patch(PATCH_NS_CHECK, return_value=None),
        patch(PATCH_EFF_NS, return_value="default"),
        patch(PATCH_CORE_V1, return_value=api),
    ):
        (sdk_step,) = backend.get_job("my-job").steps
        assert sdk_step.status == phase
        selected = sdk_step.pod_name
        result = get_training_logs("my-job", since_line=0 if cursor else None)

    if cursor and selected_has_previous:
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
    else:
        assert result["success"] is True
        assert result["data"]["logs"] == (f"{selected} crash" if selected_has_previous else "")
        assert "failure_hint" not in result["data"]
        if cursor:
            assert result["data"]["total_lines"] == 0
            assert result["data"]["next_offset"] == 0
    calls = api.read_namespaced_pod_log.call_args_list
    expected_reads = [True] if phase == "Pending" else [False, True]
    assert [(c.kwargs["name"], c.kwargs.get("previous", False)) for c in calls] == [
        (selected, previous) for previous in expected_reads
    ]
    assert calls[-1].kwargs.get("_preload_content") is (False if cursor else None)


@pytest.mark.parametrize(
    "job",
    [
        SimpleNamespace(steps=[]),
        SimpleNamespace(steps=[SimpleNamespace(name="node-0", pod_name=None, status="Running")]),
        RuntimeError("job discovery unavailable"),
    ],
)
def test_fallback_does_not_guess_a_pod_when_sdk_cannot_resolve_it(job: object) -> None:
    api = MagicMock()
    api.list_namespaced_pod.return_value.items = [_trainjob_pod("my-job", "node", index=0)]
    with (
        patch(PATCH_CLIENT, return_value=_make_mock_client(get_job_logs=[], get_job=job)),
        patch(PATCH_NS_CHECK, return_value=None),
        patch(PATCH_EFF_NS, return_value="default"),
        patch(PATCH_CORE_V1, return_value=api),
    ):
        result = get_training_logs("my-job")
    assert result["success"] is True
    assert result["data"]["logs"] == ""
    api.read_namespaced_pod_log.assert_not_called()
    if isinstance(job, RuntimeError):
        assert "could not be verified" in result["data"]["next_steps"][0]
    else:
        assert "next_steps" not in result["data"]


@pytest.mark.parametrize("status", ["Created", "Running"])
@pytest.mark.parametrize("blocked", [False, True])
def test_wait_timeout_keeps_last_status_and_pod_blockers(status: str, blocked: bool) -> None:
    client = MagicMock()

    def timeout(**kwargs):
        kwargs["callbacks"][0](SimpleNamespace(status=status))
        raise TimeoutError("not complete")

    client.wait_for_job_status.side_effect = timeout
    diagnostics = {
        "pods": [{"name": "node-0", "phase": "Pending"}],
        "blocking_reasons": ["Insufficient nvidia.com/gpu"] if blocked else [],
    }
    with (
        patch(PATCH_NS_CHECK, return_value=None),
        patch(PATCH_CLIENT, return_value=client),
        patch("kubeflow_mcp.trainer.api.monitoring.get_training_job_status", return_value=status),
        patch(
            "kubeflow_mcp.trainer.api.monitoring.get_training_pod_diagnostics",
            return_value=diagnostics,
        ),
    ):
        result = wait_for_training("my-job", timeout_seconds=10)
    assert result["data"]["status"] == status
    assert result["data"]["reached"] is False
    assert result["data"]["blocking_reasons"] == diagnostics["blocking_reasons"]
    hint = result["data"]["hint"]
    if blocked:
        assert "blocking_reasons" in hint
    elif status == "Running":
        assert "wait_for_training again" in hint
        assert "scheduling issues" not in hint
    else:
        assert "get_training_events" in hint


@pytest.mark.parametrize("cursor", [False, True])
@pytest.mark.parametrize("pods_exist", [False, True])
def test_empty_logs_distinguish_unknown_steps_from_absent_pods(
    cursor: bool, pods_exist: bool
) -> None:
    client = MagicMock()
    client.get_job_logs.return_value = iter(())
    client.get_job.return_value = SimpleNamespace(steps=[])
    api = MagicMock()
    api.list_namespaced_pod.return_value.items = (
        [
            SimpleNamespace(
                metadata=SimpleNamespace(
                    labels={
                        trainer_constants.JOBSET_RJOB_NAME_LABEL: "node",
                        trainer_constants.JOB_INDEX_LABEL: str(i),
                    }
                )
            )
            for i in range(2)
        ]
        if pods_exist
        else []
    )
    with (
        patch(PATCH_NS_CHECK, return_value=None),
        patch(PATCH_CLIENT, return_value=client),
        patch("kubeflow_mcp.trainer.api.monitoring.get_core_v1_api", return_value=api),
        patch(
            "kubeflow_mcp.trainer.api.monitoring.get_trainer_effective_namespace",
            return_value="workloads",
        ),
    ):
        result = get_training_logs("my-job", step="node-5", since_line=0 if cursor else None)
    assert result["success"] is True
    hint = result["data"]["next_steps"][0]
    if pods_exist:
        assert "Available steps: node-0, node-1" in hint
        assert "deleted" not in hint
    else:
        assert "No pods remain" in hint
    api.read_namespaced_pod_log.assert_not_called()


@pytest.fixture(autouse=True)
def _offline_pod_diagnostics():
    """Pod detail parsing is exercised separately with Kubernetes model fixtures."""
    with patch("kubeflow_mcp.trainer.api.monitoring.get_training_pod_diagnostics", return_value={}):
        yield
