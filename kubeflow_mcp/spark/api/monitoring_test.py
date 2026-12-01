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

from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.spark.api import monitoring
from kubeflow_mcp.spark.api.monitoring import _TRUNCATION_MARKER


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


def _wrapped_pod_404() -> RuntimeError:
    """A pod log 404 the way the SDK raises it: RuntimeError from RuntimeError from 404."""
    from kubernetes.client.exceptions import ApiException

    inner = RuntimeError("Failed to retrieve pod logs.")
    inner.__cause__ = ApiException(status=404)
    outer = RuntimeError("Failed to get logs for SparkApplication: default/x")
    outer.__cause__ = inner
    return outer


def _failing_stream(exc: Exception):
    """A log iterator that fails while being read, like the SDK's generator."""
    raise exc
    yield  # pragma: no cover - makes this a generator


class TestJobLogs:
    def test_logs_are_bounded_like_session_logs(self, mock_spark_client):
        mock_spark_client.get_job_logs.return_value = iter([f"line{i}" for i in range(10)])
        out = monitoring.get_spark_job_logs("x", tail_lines=3)
        assert out["success"] is True
        assert out["data"]["name"] == "x"
        assert out["data"]["lines"] == 3
        assert out["data"]["truncated"] is True
        assert out["data"]["logs"].splitlines()[1:] == ["line7", "line8", "line9"]
        mock_spark_client.get_job_logs.assert_called_once_with("x", follow=False)

    def test_trailing_empty_item_does_not_cost_a_line(self, mock_spark_client):
        """The SDK splits the log on newlines, so it ends with an empty item."""
        mock_spark_client.get_job_logs.return_value = iter(["a", "", "b", "c", "d", ""])
        out = monitoring.get_spark_job_logs("x", tail_lines=4)
        assert out["data"]["lines"] == 4
        assert out["data"]["logs"].splitlines()[1:] == ["", "b", "c", "d"]

    def test_long_blank_run_is_not_materialized(self, mock_spark_client):
        """Blank lines are replayed lazily, so a huge run inside the log stays cheap."""
        mock_spark_client.get_job_logs.return_value = iter(["a", *[""] * 1_000_000, "b"])
        out = monitoring.get_spark_job_logs("x", tail_lines=2)
        assert out["data"]["logs"].splitlines()[1:] == ["", "b"]

    def test_invalid_name_is_rejected_before_sdk_call(self, mock_spark_client):
        out = monitoring.get_spark_job_logs("Not a valid/name")
        assert out["error_code"] == "VALIDATION_ERROR"
        mock_spark_client.get_job_logs.assert_not_called()

    def test_invalid_tail_lines(self, mock_spark_client):
        out = monitoring.get_spark_job_logs("x", tail_lines=0)
        assert out["error_code"] == "VALIDATION_ERROR"
        mock_spark_client.get_job_logs.assert_not_called()

    def test_missing_job_is_resource_not_found(self, mock_spark_client):
        from kubernetes.client.exceptions import ApiException

        exc = RuntimeError("Spark job not found: default/x")
        exc.__cause__ = ApiException(status=404)
        mock_spark_client.get_job_logs.side_effect = exc
        out = monitoring.get_spark_job_logs("x", namespace="analytics")
        assert out["error_code"] == "RESOURCE_NOT_FOUND"
        assert out["hint"] == "Find jobs with list_spark_jobs(namespace='analytics')"

    def test_job_without_driver_pod_is_validation_error(self, mock_spark_client):
        mock_spark_client.get_job_logs.side_effect = RuntimeError(
            "No driver pod for SparkApplication: default/x"
        )
        out = monitoring.get_spark_job_logs("x")
        assert out["error_code"] == "VALIDATION_ERROR"
        assert "not started" in out["error"]

    def test_deleted_driver_pod_is_not_reported_as_missing_job(self, mock_spark_client):
        """The job exists but its pod is gone: say so, not "job not found"."""
        mock_spark_client.get_job_logs.return_value = _failing_stream(_wrapped_pod_404())
        out = monitoring.get_spark_job_logs("x", namespace="analytics")
        assert out["error_code"] == "VALIDATION_ERROR"
        assert "no longer exists" in out["error"]
        assert "get_spark_job(name='x', namespace='analytics')" in out["hint"]

    def test_other_read_failure_stays_sdk_error(self, mock_spark_client):
        mock_spark_client.get_job_logs.return_value = _failing_stream(
            RuntimeError("Timeout to get logs for SparkApplication: default/x")
        )
        out = monitoring.get_spark_job_logs("x")
        assert out["error_code"] == "SDK_ERROR"


def _wrapped_403() -> RuntimeError:
    from kubernetes.client.exceptions import ApiException

    exc = RuntimeError("Failed to get logs for SparkApplication: team-b/x")
    exc.__cause__ = ApiException(status=403, reason="Forbidden")
    return exc


class TestJobLogsForbidden:
    """A 403 is the caller's RBAC, not an outage, so it must not count toward the shared breaker."""

    def test_forbidden_lookup_is_permission_denied(self, mock_spark_client):
        mock_spark_client.get_job_logs.side_effect = _wrapped_403()
        out = monitoring.get_spark_job_logs("x", namespace="team-b")
        assert out["error_code"] == "PERMISSION_DENIED"
        assert "pods/log" in out["hint"]

    def test_forbidden_while_reading_is_permission_denied(self, mock_spark_client):
        mock_spark_client.get_job_logs.return_value = _failing_stream(_wrapped_403())
        out = monitoring.get_spark_job_logs("x", namespace="team-b")
        assert out["error_code"] == "PERMISSION_DENIED"
