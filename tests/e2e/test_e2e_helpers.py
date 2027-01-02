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

"""Unit tests for E2E helpers. These run without a cluster, unlike the E2E suite."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.e2e.test_kubernetes_e2e import _call_tool, _cleanup_trainjob, _job_diagnostics


class _FakeSession:
    def __init__(self, result=None, exc=None):
        self._result, self._exc = result, exc

    async def call_tool(self, name, arguments=None):
        if self._exc is not None:
            raise self._exc
        return self._result


def _result(payload: dict, is_error: bool) -> SimpleNamespace:
    return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(payload))], is_error=is_error)


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        (_FakeSession(_result({"success": True}, is_error=False)), None),
        (
            _FakeSession(_result({"error_code": "RESOURCE_NOT_FOUND"}, is_error=True)),
            None,
        ),
        (
            _FakeSession(_result({"error_code": "KUBERNETES_ERROR"}, is_error=True)),
            "failed",
        ),
        (_FakeSession(exc=RuntimeError("connection lost")), "raised"),
    ],
    ids=["deleted", "already-gone", "error-result", "exception"],
)
async def test_cleanup_trainjob_reports_failures(session, expected):
    error = await _cleanup_trainjob(session, "job-a", "default")

    if expected is None:
        assert error is None
    else:
        assert expected in error
        assert "job-a" in error


class _HangingSession:
    async def call_tool(self, name, arguments=None):
        await asyncio.sleep(5)


async def test_cleanup_and_diagnostics_bound_hung_requests():
    cleanup_err = await _cleanup_trainjob(_HangingSession(), "job-hung", "default", timeout=0.05)
    assert cleanup_err is not None
    assert "timed out" in cleanup_err

    diag = await _job_diagnostics(_HangingSession(), "job-hung", "default", timeout=0.05)
    assert "timed out" in diag


class _SequenceSession:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    async def call_tool(self, name, arguments=None):
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


async def test_call_tool_retries_transient_rate_limit():
    session = _SequenceSession(
        [
            _result({"error": "Rate limit exceeded", "error_code": "RATE_LIMITED"}, is_error=True),
            _result({"success": True, "data": {"ok": 1}}, is_error=False),
        ]
    )

    data = await _call_tool(session, "list_runtimes", rate_limit_retries=2, rate_limit_delay=0.0)

    assert data == {"success": True, "data": {"ok": 1}}
    assert session.calls == 2


async def test_call_tool_returns_rate_limit_after_retries_exhausted():
    rate_limited = _result(
        {"error": "Rate limit exceeded", "error_code": "RATE_LIMITED"}, is_error=True
    )
    session = _SequenceSession([rate_limited, rate_limited])

    data = await _call_tool(session, "list_runtimes", rate_limit_retries=1, rate_limit_delay=0.0)

    assert data["error_code"] == "RATE_LIMITED"
    assert session.calls == 2
