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

"""Tests for spark monitoring tools (SparkConnect driver logs)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.common.constants import is_infrastructure_error
from kubeflow_mcp.spark.api import monitoring
from kubeflow_mcp.spark.api.monitoring import _TRUNCATION_MARKER


def _log_read_error(status: int, message: str) -> RuntimeError:
    """An API error on the log read, wrapped twice the way the SDK does."""
    from kubernetes.client.exceptions import ApiException

    api_error = ApiException(status=status, reason="Bad Request")
    api_error.body = json.dumps({"kind": "Status", "message": message, "code": status})
    inner = RuntimeError("Failed to retrieve pod logs.")
    inner.__cause__ = api_error
    outer = RuntimeError("Failed to get logs for SparkConnect: default/x")
    outer.__cause__ = inner
    return outer


class TestLogs:
    def test_logs_enforce_total_character_budget_for_long_line(self):
        client = MagicMock()
        client.get_session_logs.return_value = iter(["x" * (monitoring.MAX_LOG_CHARS * 3)])
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("valid-name")
        assert out["success"] is True
        assert len(out["data"]["logs"]) <= monitoring.MAX_LOG_CHARS
        assert out["data"]["truncated"] is True
        assert "truncated" in out["data"]["logs"]

    def test_invalid_session_name_is_rejected_before_sdk_call(self):
        client = MagicMock()
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("Not a valid/name")
        assert out["success"] is False
        assert out["error_code"] == "VALIDATION_ERROR"
        client.get_session_logs.assert_not_called()

    def test_logs_bounded_and_truncation_flagged(self, mock_spark_client):
        mock_spark_client.get_session_logs.return_value = iter([f"line{i}" for i in range(10)])
        out = monitoring.get_spark_session_logs("x", tail_lines=3)
        assert out["success"] is True
        assert out["data"]["lines"] == 3
        assert out["data"]["truncated"] is True
        # Truncated output carries the marker, then the tail of the window.
        assert out["data"]["logs"].splitlines() == [
            _TRUNCATION_MARKER.strip(),
            "line7",
            "line8",
            "line9",
        ]

    def test_reported_line_count_matches_returned_logs(self, mock_spark_client):
        """``lines`` must describe the payload actually returned, including when
        the character budget trims more than the line window did."""
        long_line = "x" * (monitoring.MAX_LOG_CHARS // 2)
        mock_spark_client.get_session_logs.return_value = iter([long_line] * 5)
        out = monitoring.get_spark_session_logs("x", tail_lines=5)
        assert out["data"]["truncated"] is True
        assert len(out["data"]["logs"]) <= monitoring.MAX_LOG_CHARS
        returned = out["data"]["logs"].splitlines()[1:]  # drop the marker
        assert out["data"]["lines"] == len(returned)

    @pytest.mark.parametrize(
        "message",
        [
            # Wording raised by released kubeflow[spark] 0.4.x.
            "No server pod for SparkConnect: default/x",
            # Wording matching the `driver_pod_name` field on SDK `main`.
            "No driver pod for SparkConnect: default/x",
        ],
    )
    def test_missing_server_pod_is_validation_error(self, message):
        client = MagicMock()
        client.get_session_logs.side_effect = RuntimeError(message)
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("x")
        assert out["success"] is False
        assert out["error_code"] == "VALIDATION_ERROR"

    def test_missing_server_pod_detected_through_cause_chain(self):
        client = MagicMock()
        wrapped = RuntimeError("Failed to get logs for SparkConnect: default/x")
        wrapped.__cause__ = RuntimeError("No server pod for SparkConnect: default/x")
        client.get_session_logs.side_effect = wrapped
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("x")
        assert out["error_code"] == "VALIDATION_ERROR"

    @pytest.mark.parametrize(
        ("suffix", "reason"),
        [
            (": ContainerCreating", "ContainerCreating"),
            (": image can't be pulled", "image can't be pulled"),
            (": trying and failing to pull image", "trying and failing to pull image"),
            # The kubelet's wording when the container state is not known yet.
            (" - no logs yet", "no reason given"),
        ],
    )
    def test_container_not_started_does_not_count_toward_breaker(
        self, mock_spark_client, suffix, reason
    ):
        mock_spark_client.get_session_logs.side_effect = _log_read_error(
            400, f'container "spark" in pod "x-server" is waiting to start{suffix}'
        )
        out = monitoring.get_spark_session_logs("x")
        assert out["error_code"] == "VALIDATION_ERROR"
        assert not is_infrastructure_error(out)
        assert f"has not started ({reason})" in out["error"]
        assert "kubectl describe pod" in out["hint"]

    @pytest.mark.parametrize(
        ("status", "message"),
        [
            (400, "a container name must be specified for pod x-server, choose one of: [a b]"),
            (500, 'container "spark" in pod "x-server" is waiting to start: ContainerCreating'),
        ],
    )
    def test_other_log_errors_are_not_reported_as_not_started(
        self, mock_spark_client, status, message
    ):
        mock_spark_client.get_session_logs.side_effect = _log_read_error(status, message)
        out = monitoring.get_spark_session_logs("x")
        assert out["error_code"] == "SDK_ERROR"
        assert "has not started" not in out["error"]

    def test_forbidden_logs_are_permission_denied(self):
        from kubernetes.client.exceptions import ApiException

        client = MagicMock()
        wrapped = RuntimeError("Failed to get logs for SparkConnect: team-b/x")
        wrapped.__cause__ = ApiException(status=403, reason="Forbidden")
        client.get_session_logs.side_effect = wrapped
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("x", namespace="team-b")
        assert out["error_code"] == "PERMISSION_DENIED"
        assert "pods/log" in out["hint"]

    def test_unrelated_sdk_failure_stays_sdk_error(self):
        client = MagicMock()
        client.get_session_logs.side_effect = RuntimeError("connection refused")
        with patch.object(monitoring, "get_spark_client_for_namespace", return_value=client):
            out = monitoring.get_spark_session_logs("x")
        assert out["error_code"] == "SDK_ERROR"
