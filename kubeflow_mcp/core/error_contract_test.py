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

"""Agent-facing error contract.

Every failure a client can observe must carry ``success: False`` and a stable
``error_code``, so an agent can decide whether to retry, correct its input, or
ask for permission without parsing the human-readable message.

The paths covered here are the ones that previously returned a plain dict:
rate limited and circuit open in the audit wrapper, and unknown tool, invalid
arguments, circuit open and tool exception in ``execute_tool``. The full-mode
failures that reach the client without a structured body are covered at the end.
"""

import ast
import re
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from kubernetes.client.exceptions import ApiException

from kubeflow_mcp import pipelines, trainer
from kubeflow_mcp.common.constants import (
    CALLER_ERROR_CODES,
    RETRIABLE_ERROR_CODES,
    UNCLASSIFIED_ERROR_CODES,
    ErrorCode,
    is_retriable_error,
)
from kubeflow_mcp.core import dynamic_tools, server
from kubeflow_mcp.core.dynamic_tools import get_mode_tools
from kubeflow_mcp.core.middleware import ToolErrorMiddleware
from kubeflow_mcp.core.resilience import CircuitBreaker, CircuitState, RateLimiter, get_breaker
from kubeflow_mcp.trainer.api import platform

ALL_ERROR_CODES = {
    value
    for name, value in vars(ErrorCode).items()
    if not name.startswith("_") and isinstance(value, str)
}
CLASSIFIED_ERROR_CODES = RETRIABLE_ERROR_CODES | CALLER_ERROR_CODES | UNCLASSIFIED_ERROR_CODES


def probe_tool(name: str) -> dict:
    """Read-only tool used to exercise the wrappers."""
    return {"success": True, "data": {"name": name}}


def failing_tool(name: str) -> dict:
    """Tool that raises, standing in for an SDK or API failure."""
    raise RuntimeError("cluster unreachable")


@pytest.fixture(autouse=True)
def _registry() -> Iterator[None]:
    dynamic_tools.init_dynamic_tools([probe_tool, failing_tool], {})
    yield
    dynamic_tools.TOOL_REGISTRY.clear()
    dynamic_tools.TOOL_HIERARCHY.clear()
    dynamic_tools._embedding_cache.reset()


def _trip(breaker: CircuitBreaker) -> None:
    """Force the breaker open and keep it there for the duration of the test."""
    breaker.state = CircuitState.OPEN
    breaker.failure_count = breaker.failure_threshold
    breaker.last_failure_time = time.monotonic()
    breaker.recovery_timeout = 3600.0


def assert_error_contract(result: dict[str, Any], expected_code: str) -> None:
    assert isinstance(result, dict)
    assert result["success"] is False
    assert result["error_code"] == expected_code
    assert isinstance(result["error"], str) and result["error"]
    assert "traceback" not in result["error"]
    assert expected_code in CLASSIFIED_ERROR_CODES


def test_every_error_code_is_classified_exactly_once() -> None:
    # A new code that lands in no set would leave clients unable to decide what
    # to do with it, and one in two sets would give them contradictory advice.
    sets = {
        "RETRIABLE_ERROR_CODES": RETRIABLE_ERROR_CODES,
        "CALLER_ERROR_CODES": CALLER_ERROR_CODES,
        "UNCLASSIFIED_ERROR_CODES": UNCLASSIFIED_ERROR_CODES,
    }
    for code in sorted(ALL_ERROR_CODES):
        homes = [name for name, codes in sets.items() if code in codes]
        assert len(homes) == 1, f"{code} is in {homes or 'no set'}, expected exactly one"
    assert CLASSIFIED_ERROR_CODES == ALL_ERROR_CODES, "a set holds a code ErrorCode does not define"


def test_sdk_error_is_not_retriable() -> None:
    # execute_tool returns SDK_ERROR for any exception, including bad input
    # inside the tool, so telling the agent to resend unchanged can loop.
    assert not is_retriable_error({"success": False, "error_code": ErrorCode.SDK_ERROR})


@pytest.mark.parametrize("status", [403, 500])
def test_kubernetes_error_is_not_retriable(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    # inspect_crd is read-only, so repeating it is safe, but it returns the same code
    # for an RBAC denial and an outage. The code alone cannot promise a retry helps.
    def fail() -> None:
        raise ApiException(status=status)

    monkeypatch.setattr(platform.mcp_utils, "get_apiextensions_api", fail)
    result = platform.inspect_crd("trainjobs.trainer.kubeflow.org")

    annotations = trainer.CLIENT_TOOL_ANNOTATIONS["inspect_crd"]
    assert annotations["readOnlyHint"] is True
    assert_error_contract(result, ErrorCode.KUBERNETES_ERROR)
    assert result["error_code"] in UNCLASSIFIED_ERROR_CODES
    assert not is_retriable_error(result, annotations)


# Transient does not mean safe to repeat. A TIMEOUT comes from inside the tool, so a
# write may have been applied before the failure was reported. Each tool below can
# return the code it is paired with.


@pytest.mark.parametrize(
    ("annotations", "code", "retriable"),
    [
        (pipelines.CLIENT_TOOL_ANNOTATIONS["create_pipeline_run"], ErrorCode.TIMEOUT, False),
        (trainer.CLIENT_TOOL_ANNOTATIONS["create_runtime"], ErrorCode.KUBERNETES_ERROR, False),
        (pipelines.CLIENT_TOOL_ANNOTATIONS["stop_pipeline_run"], ErrorCode.TIMEOUT, True),
        (trainer.CLIENT_TOOL_ANNOTATIONS["delete_runtime"], ErrorCode.KUBERNETES_ERROR, False),
        ({"readOnlyHint": True}, ErrorCode.TIMEOUT, True),
        ({"readOnlyHint": True}, ErrorCode.SDK_ERROR, False),
        (None, ErrorCode.TIMEOUT, False),
        (None, ErrorCode.KUBERNETES_ERROR, False),
    ],
)
def test_failure_inside_the_tool_is_retriable_only_if_safe_to_repeat(
    annotations: dict[str, Any] | None, code: str, retriable: bool
) -> None:
    result = {"success": False, "error_code": code}
    assert is_retriable_error(result, annotations) is retriable


def test_wrapper_rejections_never_run_the_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    # is_retriable_error() says yes to these two codes for any tool, which is only
    # right while the wrappers return them before the tool is called.
    calls: list[str] = []

    def write_tool(name: str) -> dict[str, Any]:
        calls.append(name)
        return {"success": True, "data": {"name": name}}

    dynamic_tools.init_dynamic_tools([write_tool], {})
    limiter = RateLimiter(rate=1e-9, capacity=1.0)  # never refills during the test
    limiter.acquire()
    monkeypatch.setattr(server, "_rate_limiter", limiter)
    results = [server._audit_wrap(write_tool)(name="x")]

    monkeypatch.setattr(server, "_rate_limiter", None)
    _trip(get_breaker("write_tool"))
    results.append(server._audit_wrap(write_tool)(name="x"))
    results.append(dynamic_tools.execute_tool("write_tool", {"name": "x"}))

    codes = [result["error_code"] for result in results]
    assert codes == [ErrorCode.RATE_LIMITED, ErrorCode.CIRCUIT_OPEN, ErrorCode.CIRCUIT_OPEN]
    assert all(is_retriable_error(result) for result in results)
    assert calls == []


def test_rate_limited_returns_the_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateLimiter(rate=1e-9, capacity=1.0)  # never refills during the test
    limiter.acquire()
    monkeypatch.setattr(server, "_rate_limiter", limiter)

    result = server._audit_wrap(probe_tool)(name="x")

    assert_error_contract(result, ErrorCode.RATE_LIMITED)
    assert result["tool"] == "probe_tool"
    assert is_retriable_error(result)


def test_circuit_open_returns_the_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_rate_limiter", None)
    _trip(get_breaker("probe_tool"))

    result = server._audit_wrap(probe_tool)(name="x")

    assert_error_contract(result, ErrorCode.CIRCUIT_OPEN)
    assert result["tool"] == "probe_tool"
    assert is_retriable_error(result)


def test_unknown_tool_returns_the_contract() -> None:
    result = dynamic_tools.execute_tool("delete_runtime", {})

    assert_error_contract(result, ErrorCode.TOOL_NOT_FOUND)
    assert "probe_tool" in result["details"]["available"]
    assert not is_retriable_error(result)


def test_invalid_arguments_return_the_contract() -> None:
    result = dynamic_tools.execute_tool("probe_tool", {"nmae": "typo"})

    assert_error_contract(result, ErrorCode.VALIDATION_ERROR)
    assert result["tool"] == "probe_tool"
    assert not is_retriable_error(result)


def test_execute_tool_circuit_open_returns_the_contract() -> None:
    _trip(get_breaker("probe_tool"))

    result = dynamic_tools.execute_tool("probe_tool", {"name": "x"})

    assert_error_contract(result, ErrorCode.CIRCUIT_OPEN)
    assert result["tool"] == "probe_tool"


def test_tool_exception_returns_the_contract() -> None:
    result = dynamic_tools.execute_tool("failing_tool", {"name": "x"})

    assert_error_contract(result, ErrorCode.SDK_ERROR)
    assert result["tool"] == "failing_tool"
    assert result["details"]["exception"] == "RuntimeError"
    assert "traceback" not in result["details"]
    assert result["error_code"] in UNCLASSIFIED_ERROR_CODES
    assert not is_retriable_error(result)


def test_successful_call_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_rate_limiter", None)

    result = dynamic_tools.execute_tool("probe_tool", {"name": "x"})

    assert result["success"] is True
    assert "error_code" not in result


# A hint is only useful if the agent can act on it, and the two dynamic modes
# register different meta-tools: list_tools and describe_tools exist only in
# progressive, find_tools only in semantic. Naming a registered tool is not
# enough either: find_tools requires a query, so a bare find_tools() fails. The
# test below parses every call a hint suggests and runs it against that mode's
# meta-tools, so a hint that cannot be followed as written fails here.

_SUGGESTED_CALL = re.compile(r"\b\w+\([^()]*\)")


def _calls_suggested_by(hint: str) -> list[ast.Call]:
    calls = []
    for text in _SUGGESTED_CALL.findall(hint):
        node = ast.parse(text, mode="eval").body
        assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name), text
        calls.append(node)
    return calls


def _run_suggested_call(call: ast.Call, registered: dict[str, Any]) -> Any:
    name = call.func.id  # type: ignore[attr-defined]
    assert name in registered, f"hint suggests {name}, which is not registered in this mode"
    args = [ast.literal_eval(arg) for arg in call.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
    return registered[name](*args, **kwargs)


@pytest.mark.parametrize("mode", ["progressive", "semantic"])
def test_every_call_a_hint_suggests_succeeds_in_that_mode(mode: str) -> None:
    dynamic_tools.init_dynamic_tools([probe_tool, failing_tool], {}, mode=mode)
    registered = {func.__name__: func for func in get_mode_tools(mode)}

    hints = [
        dynamic_tools.execute_tool("delete_runtime", {})["hint"],
        dynamic_tools.execute_tool("probe_tool", {"nmae": "typo"})["hint"],
    ]

    for hint in hints:
        assert hint, "every caller-error path should suggest a recovery step"
        for call in _calls_suggested_by(hint):
            result = _run_suggested_call(call, registered)
            assert isinstance(result, dict)
            assert "error" not in result and "error_code" not in result, (
                f"{mode} hint suggests {ast.unparse(call)}, which fails: {result}"
            )


def test_semantic_unknown_tool_hint_lists_every_tool() -> None:
    dynamic_tools.init_dynamic_tools([probe_tool, failing_tool], {}, mode="semantic")

    hint = dynamic_tools.execute_tool("delete_runtime", {})["hint"]
    (call,) = _calls_suggested_by(hint)
    result = _run_suggested_call(call, {"find_tools": dynamic_tools.find_tools})

    assert {tool["name"] for tool in result["tools"]} == {"probe_tool", "failing_tool"}


def test_semantic_mode_does_not_send_the_agent_to_describe_tools() -> None:
    # Regression for the describe_tools suggestion: semantic mode registers
    # find_tools and execute_tool only, so describe_tools is not callable there.
    dynamic_tools.init_dynamic_tools([probe_tool], {}, mode="semantic")

    result = dynamic_tools.execute_tool("probe_tool", {"nmae": "typo"})

    assert "describe_tools" not in result["hint"]
    assert result["error_code"] == ErrorCode.VALIDATION_ERROR


def test_progressive_mode_points_at_the_schema_for_the_failing_tool() -> None:
    dynamic_tools.init_dynamic_tools([probe_tool], {}, mode="progressive")

    result = dynamic_tools.execute_tool("probe_tool", {"nmae": "typo"})

    assert "describe_tools(['probe_tool'])" in result["hint"]


# Two full-mode failures reach the client without a structured body: FastMCP
# rejecting arguments before the tool runs, and a tool raising instead of
# returning a ToolError. They share isError with no structuredContent, so a
# missing body alone does not mean invalid input. The design doc tells clients to
# tell them apart by the text, so these tests pin both texts through a real MCP
# client and check a ToolError still arrives as a structured body.


def needs_name(name: str) -> dict[str, Any]:
    """Tool with a required argument, for FastMCP schema validation."""
    return {"success": True, "data": {"name": name}}


def raising_tool(name: str) -> dict[str, Any]:
    """Tool that raises instead of returning a ToolError."""
    raise RuntimeError("cluster unreachable")


def contract_tool(name: str) -> dict[str, Any]:
    """Tool that reports its failure through the contract."""
    return {"success": False, "error": "bad name", "error_code": ErrorCode.VALIDATION_ERROR}


def _full_mode_server() -> FastMCP:
    mcp = FastMCP("error-contract")
    mcp.add_middleware(ToolErrorMiddleware())
    for func in (needs_name, raising_tool, contract_tool):
        mcp.tool(server._audit_wrap(func))
    return mcp


_SCHEMA_REJECTION = re.compile(r"^\d+ validation errors? for call\[(\w+)\]")


async def test_unstructured_errors_are_distinguishable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_rate_limiter", None)

    async with Client(_full_mode_server()) as client:
        rejected = await client.call_tool("needs_name", {}, raise_on_error=False)
        raised = await client.call_tool("raising_tool", {"name": "x"}, raise_on_error=False)
        reported = await client.call_tool("contract_tool", {"name": "x"}, raise_on_error=False)

    for result in (rejected, raised):
        assert result.is_error is True
        assert result.structured_content is None

    rejected_text = rejected.content[0].text  # type: ignore[union-attr]
    raised_text = raised.content[0].text  # type: ignore[union-attr]

    match = _SCHEMA_REJECTION.match(rejected_text)
    assert match and match.group(1) == "needs_name", rejected_text
    assert "name" in rejected_text

    assert not _SCHEMA_REJECTION.match(raised_text), raised_text
    assert raised_text.startswith("Error calling tool 'raising_tool'"), raised_text

    assert reported.is_error is True
    assert reported.structured_content is not None
    assert reported.structured_content["error_code"] == ErrorCode.VALIDATION_ERROR


async def test_tool_exception_in_full_mode_reaches_the_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The unstructured exception is a server failure, not a caller error: the
    # audit wrapper must count it against the breaker before FastMCP reports it.
    monkeypatch.setattr(server, "_rate_limiter", None)
    breaker = get_breaker("raising_tool")
    before = breaker.failure_count

    async with Client(_full_mode_server()) as client:
        await client.call_tool("raising_tool", {"name": "x"}, raise_on_error=False)

    assert breaker.failure_count == before + 1
