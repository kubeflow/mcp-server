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

"""Bounded pod-log transport tests (no cluster or eager SDK log iterator)."""

from collections.abc import Callable
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client.exceptions import ApiException
from urllib3.response import HTTPResponse

from kubeflow_mcp.trainer.api import monitoring


class CountingBody(BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0
        self.requests: list[int] = []

    def read(self, size: int = -1) -> bytes:
        assert 0 < size <= monitoring.LOG_READ_CHUNK_BYTES, "Unbounded HTTP read"
        self.requests.append(size)
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def response_for(data: bytes) -> tuple[HTTPResponse, CountingBody, MagicMock]:
    body = CountingBody(data)
    connection = MagicMock()
    pool = MagicMock()
    response = HTTPResponse(body=body, preload_content=False, connection=connection, pool=pool)
    return response, body, pool


@pytest.mark.parametrize("count", [9999, 10000, 10001, 1000000])
@pytest.mark.parametrize("trailing_newline", [False, True])
def test_line_cap_reads_bounded_prefix_and_closes(count, trailing_newline):
    data = b"x\n" * count
    if not trailing_newline:
        data = data[:-1]
    response, body, pool = response_for(data)
    connection = response.connection
    lines, truncated = monitoring._read_bounded_log_lines(response)
    assert lines == ["x"] * min(count, monitoring.MAX_LOG_BUFFER_LINES)
    assert truncated is (count > monitoring.MAX_LOG_BUFFER_LINES)
    assert body.bytes_read <= 2 * monitoring.MAX_LOG_BUFFER_LINES + monitoring.LOG_READ_CHUNK_BYTES
    assert body.closed
    connection.close.assert_called_once()
    pool._put_conn.assert_called_once_with(connection)


@pytest.mark.parametrize("data", [b"", b"a", b"a\n", b"\n", b"a\r\nb\rc\n\n"])
@pytest.mark.parametrize("chunk_size", [1, 2, 7])
def test_chunk_boundaries_match_splitlines(data, chunk_size, monkeypatch):
    monkeypatch.setattr(monitoring, "LOG_READ_CHUNK_BYTES", chunk_size)
    response, body, pool = response_for(data)
    lines, truncated = monitoring._read_bounded_log_lines(response)
    assert lines == data.decode().splitlines()
    assert not truncated
    assert body.closed
    pool._put_conn.assert_called_once()


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
def test_utf8_and_unicode_line_endings(chunk_size, monkeypatch):
    monkeypatch.setattr(monitoring, "LOG_READ_CHUNK_BYTES", chunk_size)
    text = "학습 🚀\r\n다음\u2028끝\x85last"
    response, _, _ = response_for(text.encode())
    assert monitoring._read_bounded_log_lines(response) == (text.splitlines(), False)


@pytest.mark.parametrize(
    "data, expected, truncated",
    [
        (b"one\ntwo\n", ["one", "two"], False),
        (b"one\ntwo\nx", ["one", "two"], True),
        (b"one\nlong-line-without-a-newline", ["one"], True),
        pytest.param(b"x" * 100000, [], True, id="100k_payload_without_newline"),
        ("one\n🚀🚀".encode(), ["one"], True),
    ],
)
def test_byte_cap_does_not_advance_over_partial_lines(data, expected, truncated, monkeypatch):
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_BYTES", 8)
    response, body, pool = response_for(data)
    assert monitoring._read_bounded_log_lines(response) == (expected, truncated)
    assert body.bytes_read <= 9
    assert body.closed
    pool._put_conn.assert_called_once()


@pytest.mark.parametrize(
    "reader", [monitoring._read_bounded_log_lines, monitoring._read_tail_log_lines]
)
@pytest.mark.parametrize("error", [OSError("connection reset"), KeyboardInterrupt()])
def test_read_failure_closes_and_releases(
    error: BaseException, reader: Callable[[Any], Any]
) -> None:
    response, body, pool = response_for(b"logs")
    connection = response.connection
    with patch.object(response, "read", side_effect=error):
        with pytest.raises(type(error)):
            reader(response)
    assert body.closed
    connection.close.assert_called_once()
    pool._put_conn.assert_called_once_with(connection)


@pytest.mark.parametrize(
    "reader", [monitoring._read_bounded_log_lines, monitoring._read_tail_log_lines]
)
def test_release_is_attempted_even_if_close_raises(reader: Callable[[Any], Any]) -> None:
    response, _, pool = response_for(b"")
    with patch.object(response, "close", side_effect=OSError("close failed")):
        with pytest.raises(OSError, match="close failed"):
            reader(response)
    pool._put_conn.assert_called_once()


@pytest.mark.parametrize(
    "step, container",
    [("node-1", "node"), ("launcher-0", "launcher"), ("model-initializer", "model-initializer")],
)
def test_cursor_uses_non_preloaded_pod_response_not_sdk_logs(step, container):
    client = MagicMock()
    client.get_job_logs.side_effect = AssertionError("must not eagerly load SDK logs")
    client.get_job.return_value = SimpleNamespace(
        steps=[
            SimpleNamespace(name="other-step", pod_name="other-pod", status="Running"),
            SimpleNamespace(name=step, pod_name="target-pod", status="Running"),
        ]
    )
    response, body, pool = response_for(b"first\nsecond\n")
    with (
        patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client),
        patch.object(monitoring, "get_core_v1_api") as core,
        patch.object(monitoring, "check_namespace_allowed", return_value=None),
    ):
        core.return_value.read_namespaced_pod_log.return_value = response
        result = monitoring.get_training_logs("job", step=step, namespace="training", since_line=0)
    assert result["success"]
    assert result["data"]["logs"] == "first\nsecond"
    client.get_job.assert_called_once_with(name="job")
    client.get_job_logs.assert_not_called()
    core.return_value.read_namespaced_pod_log.assert_called_once_with(
        name="target-pod",
        namespace="training",
        container=container,
        follow=False,
        _preload_content=False,
        _request_timeout=monitoring.K8S_TIMEOUT,
    )
    assert body.closed
    pool._put_conn.assert_called_once()


@pytest.mark.parametrize("status", ["Pending", "Running"])
def test_pending_or_missing_step_does_not_read_logs(status):
    client = MagicMock()
    client.get_job.return_value = SimpleNamespace(
        steps=[
            SimpleNamespace(name="node-0", pod_name="pod", status=status),
        ]
    )
    with patch.object(monitoring, "get_core_v1_api") as core:
        step = "node-0" if status == "Pending" else "node-1"
        assert monitoring._collect_cursor_log_lines(client, "job", step, "ns") == ([], False)
    core.assert_not_called()


@pytest.mark.parametrize(
    "error, code",
    [
        (ApiException(status=403), "PERMISSION_DENIED"),
        (ApiException(status=404), "RESOURCE_NOT_FOUND"),
        (OSError("read timeout"), "SDK_ERROR"),
    ],
)
@pytest.mark.parametrize("since_line", [None, 0])
def test_transport_errors_use_existing_tool_errors(
    error: Exception, code: str, since_line: int | None
) -> None:
    client = MagicMock()
    client.get_job.return_value = SimpleNamespace(
        steps=[
            SimpleNamespace(name="node-0", pod_name="pod", status="Running"),
        ]
    )
    with (
        patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client),
        patch.object(monitoring, "get_core_v1_api") as core,
        patch.object(monitoring, "check_namespace_allowed", return_value=None),
    ):
        core.return_value.read_namespaced_pod_log.side_effect = error
        result = monitoring.get_training_logs("job", namespace="ns", since_line=since_line)
    assert not result["success"]
    assert result["error_code"] == code


def test_line_cap_counts_incomplete_utf8_as_more_data(monkeypatch):
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_LINES", 1)
    response, _, _ = response_for(b"first\n\xe2")
    assert monitoring._read_bounded_log_lines(response) == (["first"], True)


def test_previous_logs_are_bounded_and_cannot_be_used_as_cursor(monkeypatch):
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_BYTES", 8)
    client = MagicMock()
    client.get_job.return_value = SimpleNamespace(steps=[])
    pod = SimpleNamespace(
        metadata=SimpleNamespace(
            name="pod",
            labels={
                monitoring.trainer_constants.JOBSET_RJOB_NAME_LABEL: "node",
                monitoring.trainer_constants.JOB_INDEX_LABEL: "0",
            },
        )
    )
    response, body, pool = response_for(b"x" * 100000)
    with (
        patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client),
        patch.object(monitoring, "get_core_v1_api") as core,
        patch.object(monitoring, "check_namespace_allowed", return_value=None),
    ):
        core.return_value.list_namespaced_pod.return_value = SimpleNamespace(items=[pod])
        core.return_value.read_namespaced_pod_log.return_value = response
        result = monitoring.get_training_logs("job", namespace="ns", since_line=0)
    assert not result["success"]
    assert result["error_code"] == "VALIDATION_ERROR"
    assert body.bytes_read == 9
    assert body.closed
    pool._put_conn.assert_called_once()
    core.return_value.read_namespaced_pod_log.assert_called_once_with(
        name="pod",
        namespace="ns",
        container="node",
        previous=True,
        tail_lines=1000,
        _preload_content=False,
        _request_timeout=monitoring.K8S_TIMEOUT,
    )


def _tail_logs(data: bytes, **kwargs: Any) -> tuple[dict[str, Any], MagicMock, CountingBody]:
    """Call get_training_logs in tail mode against one running pod with this log."""
    client = MagicMock()
    client.get_job_logs.side_effect = AssertionError("must not eagerly load SDK logs")
    client.get_job.return_value = SimpleNamespace(
        steps=[SimpleNamespace(name="node-0", pod_name="pod", status="Running")]
    )
    response, body, _ = response_for(data)
    with (
        patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client),
        patch.object(monitoring, "get_core_v1_api") as core,
        patch.object(monitoring, "check_namespace_allowed", return_value=None),
    ):
        core.return_value.read_namespaced_pod_log.return_value = response
        result = monitoring.get_training_logs("job", namespace="ns", **kwargs)
    return result, core.return_value, body


def test_tail_mode_asks_the_api_server_for_the_tail() -> None:
    result, api, body = _tail_logs(b"first\nsecond\n")
    assert result["data"] == {
        "job": "job",
        "step": "node-0",
        "logs": "first\nsecond",
        "lines": 2,
    }
    # No limit_bytes: with tail_lines it would cut the newest lines, not the oldest.
    api.read_namespaced_pod_log.assert_called_once_with(
        name="pod",
        namespace="ns",
        container="node",
        follow=False,
        tail_lines=monitoring.MAX_LOG_LINES,
        _preload_content=False,
        _request_timeout=monitoring.K8S_TIMEOUT,
    )
    assert body.closed


def test_tail_mode_keeps_the_newest_bytes_of_oversized_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_BYTES", 20_000)
    error = b"RuntimeError: CUDA out of memory"
    result, _, body = _tail_logs(b"x" * 100_000 + b"\n" + error + b"\n")
    data = result["data"]
    assert data["logs"].startswith("... (truncated")
    assert data["logs"].endswith(error.decode())
    assert data["failure_hint"]["category"] == "OOM"
    assert body.closed


@pytest.mark.parametrize("size", [7, 8, 9, 100])
def test_tail_reader_retains_at_most_the_byte_cap(
    size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_BYTES", 8)
    data = bytes(ord("a") + i % 26 for i in range(size))
    response, _, pool = response_for(data)
    assert monitoring._read_tail_log_lines(response) == [data[-8:].decode()]
    pool._put_conn.assert_called_once()


def test_tail_reader_tolerates_a_character_split_by_the_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(monitoring, "MAX_LOG_BUFFER_BYTES", 8)
    response, _, _ = response_for("🚀\nerror\n".encode())
    assert monitoring._read_tail_log_lines(response)[-1] == "error"


@pytest.mark.parametrize(
    "log, expected",
    [
        pytest.param(b'{"loss": 0.5, "done": true}', '{"loss": 0.5, "done": true}', id="json"),
        pytest.param(b"loss=0.5 \xff", "loss=0.5 \ufffd", id="invalid_utf8"),
    ],
)
def test_tail_mode_returns_the_log_text_as_written(log: bytes, expected: str) -> None:
    result, _, _ = _tail_logs(log)
    assert result["data"]["logs"] == expected


def test_tail_mode_max_lines_counts_carriage_return_updates() -> None:
    """Progress bars redraw with a bare CR, so one server-side line can hold many."""
    result, _, _ = _tail_logs(b"\r".join(b"step %d" % i for i in range(5000)), max_lines=2)
    assert result["data"]["logs"] == "step 4998\nstep 4999"


def _previous_logs(
    outcomes: list[Any], since_line: int | None
) -> tuple[dict[str, Any], list[CountingBody]]:
    """Read a step with no active log; each outcome is one pod's previous log or error."""
    client = MagicMock()
    client.get_job.return_value = SimpleNamespace(steps=[])
    labels = {
        monitoring.trainer_constants.JOBSET_RJOB_NAME_LABEL: "node",
        monitoring.trainer_constants.JOB_INDEX_LABEL: "0",
    }
    pods = [
        SimpleNamespace(metadata=SimpleNamespace(name=f"pod-{i}", labels=labels))
        for i in range(len(outcomes))
    ]
    reads: list[Any] = []
    bodies: list[CountingBody] = []
    for outcome in outcomes:
        if isinstance(outcome, bytes):
            outcome, body, _ = response_for(outcome)
            bodies.append(body)
        reads.append(outcome)
    with (
        patch.object(monitoring, "get_trainer_client_for_namespace", return_value=client),
        patch.object(monitoring, "get_core_v1_api") as core,
        patch.object(monitoring, "check_namespace_allowed", return_value=None),
    ):
        core.return_value.list_namespaced_pod.return_value = SimpleNamespace(items=pods)
        core.return_value.read_namespaced_pod_log.side_effect = reads
        return monitoring.get_training_logs("job", namespace="ns", since_line=since_line), bodies


@pytest.mark.parametrize("since_line", [None, 0])
@pytest.mark.parametrize(
    "outcome, hinted",
    [
        pytest.param(TimeoutError("read timed out"), True, id="timeout"),
        pytest.param(ApiException(status=403), True, id="forbidden"),
        pytest.param(ApiException(status=500), True, id="server_error"),
        pytest.param(ApiException(status=400), False, id="never_restarted"),
        pytest.param(b"", False, id="empty_log"),
    ],
)
def test_failed_previous_log_read_is_not_reported_as_empty(
    outcome: Any, hinted: bool, since_line: int | None
) -> None:
    result, _ = _previous_logs([outcome], since_line)
    assert result["success"] is True
    assert result["data"]["logs"] == ""
    if hinted:
        assert result["data"]["next_steps"] == [monitoring._LOGS_UNVERIFIED_HINT]
    else:
        assert "next_steps" not in result["data"]


def test_recovered_previous_log_is_returned_without_an_unavailable_hint() -> None:
    result, bodies = _previous_logs([TimeoutError("read timed out"), b"crash output"], None)
    assert result["data"]["logs"] == "crash output"
    assert "next_steps" not in result["data"]
    assert all(body.closed for body in bodies)
