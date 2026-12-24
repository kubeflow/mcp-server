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

"""Tests for human confirmation of mutating tools (core/confirmation.py).

The servers here register small fake tools through the real ``_audit_wrap`` and
``execute_tool``, and an in-memory FastMCP client plays the MCP client. "auto"
negotiates MCP 2026-07-28 (multi-round-trip); "legacy" negotiates 2025-11-25,
where the server asks with ``ctx.elicit()``.
"""

import json
import logging
import threading
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.elicitation import ElicitResult
from mcp import types as mcp_types

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import PreviewResponse, ToolError
from kubeflow_mcp.core import confirmation, dynamic_tools
from kubeflow_mcp.core.logging import StructuredFormatter
from kubeflow_mcp.core.resilience import CircuitState, get_breaker, reset_breakers
from kubeflow_mcp.core.server import _audit_wrap, create_server

ERAS = ["auto", "legacy"]
SHAPES = ["full", "proxy"]

_ran: list[str] = []


def delete_thing(name: str, confirmed: bool = False) -> dict[str, Any]:
    """Delete a thing (stands in for a gated tool)."""
    if not confirmed:
        return PreviewResponse(
            message=f"Will delete '{name}'. Set confirmed=True to proceed.",
            config={"name": name, "api_token": "s3cret-value"},
        ).model_dump()
    _ran.append(name)
    return {"success": True, "deleted": name}


def broken_thing(name: str, confirmed: bool = False) -> dict[str, Any]:
    """Gated tool whose preview fails validation."""
    return ToolError(error=f"bad name {name}", error_code=ErrorCode.VALIDATION_ERROR).model_dump()


def read_thing(name: str) -> dict[str, Any]:
    """Read-only tool: no confirm gate."""
    _ran.append(f"read:{name}")
    return {"success": True, "name": name}


TOOLS = [delete_thing, broken_thing, read_thing]


class User:
    """Answers elicitations like the person at the client and records what it was shown."""

    def __init__(
        self,
        action: str = "accept",
        crash: bool = False,
        content: dict[str, Any] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.action = action
        self.crash = crash
        self.content = content
        self.delay = delay
        self.asked: list[str] = []
        self.schemas: list[dict[str, Any]] = []

    async def __call__(
        self, message: str, response_type: Any, params: Any, context: Any
    ) -> ElicitResult:
        self.asked.append(message)
        schema = params.requested_schema
        if not isinstance(schema, dict):
            schema = schema.model_dump(by_alias=True)
        self.schemas.append(schema)
        if self.delay:
            await anyio.sleep(self.delay)
        if self.crash:
            raise RuntimeError("the client's dialog crashed")
        if self.action != "accept":
            return ElicitResult(action=self.action)
        if self.content is not None:
            return ElicitResult(action="accept", content=self.content)
        # Tick every boolean the form asks for, as a person would.
        return ElicitResult(action="accept", content=dict.fromkeys(schema["properties"], True))


@pytest.fixture(autouse=True)
def _reset() -> Any:
    _ran.clear()
    reset_breakers()
    confirmation._answered._expires.clear()
    yield
    dynamic_tools.init_dynamic_tools([], {})


def _server(shape: str, mode: str) -> FastMCP:
    mcp = FastMCP("confirmation-test")
    if shape == "full":
        for tool in TOOLS:
            mcp.tool()(confirmation.ask_first(_audit_wrap(tool), mode))
    else:
        dynamic_tools.init_dynamic_tools(TOOLS, {})
        execute = _audit_wrap(dynamic_tools.execute_tool, is_dynamic_execute_tool=True)
        mcp.tool()(dynamic_tools.ask_first_for_target(execute, mode))
    return mcp


def _payload(result: Any) -> dict[str, Any]:
    body = result.structured_content or {}
    if set(body) == {"result"}:
        body = body["result"]
    return body


async def _call(
    shape: str,
    mode: str,
    tool: str,
    arguments: dict[str, Any],
    *,
    user: User | None = None,
    era: str = "auto",
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {} if user is None else {"elicitation_handler": user}
    async with Client(_server(shape, mode), mode=era, **kwargs) as client:
        if shape == "proxy":
            result = await client.call_tool(
                "execute_tool", {"tool_name": tool, "arguments": arguments}, raise_on_error=False
            )
        else:
            result = await client.call_tool(tool, arguments, raise_on_error=False)
    return _payload(result)


CONFIRMED = {"name": "job-a", "confirmed": True}


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_off_runs_without_asking(shape: str, era: str) -> None:
    user = User()
    body = await _call(shape, "off", "delete_thing", CONFIRMED, user=user, era=era)
    assert body.get("deleted") == "job-a"
    assert _ran == ["job-a"]
    assert user.asked == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mode", ["elicit", "require"])
async def test_approved_call_runs_once(shape: str, era: str, mode: str) -> None:
    user = User()
    body = await _call(shape, mode, "delete_thing", CONFIRMED, user=user, era=era)
    assert body.get("deleted") == "job-a"
    assert _ran == ["job-a"]
    assert len(user.asked) == 1


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("action", ["decline", "cancel"])
async def test_declined_call_does_not_run(shape: str, era: str, action: str) -> None:
    user = User(action=action)
    body = await _call(shape, "elicit", "delete_thing", CONFIRMED, user=user, era=era)
    assert body["error_code"] == ErrorCode.CONFIRMATION_DECLINED
    assert _ran == []
    assert len(user.asked) == 1


@pytest.mark.parametrize("content", [{"approve": False}, {"approve": "false"}, {}])
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_submitting_the_form_unticked_does_not_run(
    shape: str, era: str, content: dict[str, Any]
) -> None:
    """A client that submits the form's defaults without the user has not approved."""
    body = await _call(
        shape, "elicit", "delete_thing", CONFIRMED, user=User(content=content), era=era
    )
    assert body["error_code"] == ErrorCode.CONFIRMATION_DECLINED
    assert _ran == []


@pytest.mark.parametrize("era", ERAS)
async def test_the_form_is_one_checkbox_that_starts_unticked(era: str) -> None:
    user = User(action="decline")
    await _call("full", "elicit", "delete_thing", CONFIRMED, user=user, era=era)
    (schema,) = user.schemas
    assert list(schema["properties"]) == [confirmation.APPROVE_FIELD]
    approve = schema["properties"][confirmation.APPROVE_FIELD]
    assert approve["type"] == "boolean"
    assert approve["default"] is False


@pytest.mark.parametrize("shape", SHAPES)
async def test_an_answer_put_in_the_arguments_is_not_an_answer(shape: str) -> None:
    """Only the client's input responses count, never anything the agent wrote."""
    smuggled = {
        **CONFIRMED,
        confirmation.INPUT_KEY: {"action": "accept", "content": {"approve": True}},
    }
    user = User(action="decline")
    try:
        await _call(shape, "require", "delete_thing", smuggled, user=user)
    except Exception:  # noqa: BLE001 - rejecting the unknown argument is also fine
        pass
    assert _ran == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_unconfirmed_call_previews_without_asking(shape: str, era: str) -> None:
    user = User()
    body = await _call(shape, "require", "delete_thing", {"name": "job-a"}, user=user, era=era)
    assert body["status"] == "preview"
    assert _ran == []
    assert user.asked == []


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("confirmed", "asked"), [("false", 0), ("true", 1)])
async def test_confirmed_sent_as_text_counts_as_the_tool_reads_it(
    shape: str, confirmed: str, asked: int
) -> None:
    user = User(action="decline")
    await _call(
        shape, "require", "delete_thing", {"name": "job-a", "confirmed": confirmed}, user=user
    )
    assert len(user.asked) == asked
    assert _ran == []


@pytest.mark.parametrize("shape", SHAPES)
async def test_read_only_tool_is_never_gated(shape: str) -> None:
    body = await _call(shape, "require", "read_thing", {"name": "job-a"})
    assert body.get("name") == "job-a"
    assert _ran == ["read:job-a"]


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_failed_preview_is_returned_without_asking(shape: str, era: str) -> None:
    user = User()
    body = await _call(
        shape, "require", "broken_thing", {"name": "x", "confirmed": True}, user=user, era=era
    )
    assert body["error_code"] == ErrorCode.VALIDATION_ERROR
    assert user.asked == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_elicit_mode_keeps_todays_behaviour_when_client_cannot_ask(
    shape: str, era: str
) -> None:
    body = await _call(shape, "elicit", "delete_thing", CONFIRMED, era=era)
    assert body.get("deleted") == "job-a"
    assert _ran == ["job-a"]


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_require_mode_refuses_when_client_cannot_ask(
    shape: str, era: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="kubeflow_mcp.core.confirmation"):
        body = await _call(shape, "require", "delete_thing", CONFIRMED, era=era)
    assert body["error_code"] == ErrorCode.CONFIRMATION_UNAVAILABLE
    assert _ran == []
    # Nothing else is logged for this call, so the line itself must say what was refused.
    [refused] = caplog.records
    assert refused.confirmation["outcome"] == "unavailable"
    assert refused.parameters["name"] == "job-a"


@pytest.mark.parametrize("shape", SHAPES)
async def test_failure_to_ask_fails_closed_on_older_clients(
    shape: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="kubeflow_mcp.core.confirmation"):
        body = await _call(
            shape, "elicit", "delete_thing", CONFIRMED, user=User(crash=True), era="legacy"
        )
    assert body["error_code"] == ErrorCode.CONFIRMATION_FAILED
    assert _ran == []
    # The operator gets the traceback at WARNING; the agent gets the exception's type.
    [failed] = [r for r in caplog.records if r.msg == "tool_confirmation"]
    assert failed.confirmation["outcome"] == "failed"
    assert failed.exc_info
    assert "Traceback" not in body["error"]


@pytest.mark.parametrize("shape", SHAPES)
async def test_older_clients_get_a_time_limit(
    shape: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The tool's worker thread waits for the answer, so the wait cannot be endless."""
    monkeypatch.setattr(confirmation, "ANSWER_TIMEOUT_SECONDS", 0.2)
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        body = await _call(
            shape, "elicit", "delete_thing", CONFIRMED, user=User(delay=2), era="legacy"
        )
    assert body["error_code"] == ErrorCode.CONFIRMATION_FAILED
    assert "in time" in body["error"]
    assert _ran == []
    outcomes = [r.confirmation["outcome"] for r in caplog.records if r.msg == "tool_confirmation"]
    assert outcomes == ["requested", "timeout"]


async def test_older_clients_cannot_tie_up_every_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each call waiting on the older path holds a thread, so only a few may wait."""
    waiting = threading.BoundedSemaphore(1)
    monkeypatch.setattr(confirmation, "_waiting", waiting)
    waiting.acquire()  # one approval request is already waiting
    user = User()
    try:
        body = await _call("full", "elicit", "delete_thing", CONFIRMED, user=user, era="legacy")
    finally:
        waiting.release()
    assert body["error_code"] == ErrorCode.CONFIRMATION_FAILED
    assert "already waiting" in body["error"]
    assert user.asked == []
    assert _ran == []


async def test_a_waiting_slot_is_given_back_after_each_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confirmation, "_waiting", threading.BoundedSemaphore(1))
    for answer in ("decline", "accept", "accept"):
        await _call(
            "full", "elicit", "delete_thing", CONFIRMED, user=User(action=answer), era="legacy"
        )
    assert _ran == ["job-a", "job-a"]


@pytest.mark.parametrize("shape", SHAPES)
async def test_failure_to_ask_runs_nothing_on_round_trip_clients(shape: str) -> None:
    """The client never retries, so the server never gets an approval to act on."""
    try:
        await _call(shape, "elicit", "delete_thing", CONFIRMED, user=User(crash=True))
    except Exception:  # noqa: BLE001 - the client may surface its own error either way
        pass
    assert _ran == []


@pytest.mark.parametrize("era", ERAS)
async def test_user_sees_the_preview_without_secrets_or_agent_hints(era: str) -> None:
    user = User(action="decline")
    await _call("full", "elicit", "delete_thing", CONFIRMED, user=user, era=era)
    (message,) = user.asked
    assert "delete_thing" in message
    assert "Will delete 'job-a'." in message
    assert "s3cret-value" not in message
    assert "Set confirmed=True" not in message


def _question(tool: str, preview: Any, arguments: dict[str, Any] | None = None) -> str:
    return confirmation.build_message(tool, preview, arguments or {})


def test_destructive_tools_are_called_destructive() -> None:
    preview = {"status": "preview", "message": "Will delete.", "config": {"job": "a"}}
    assert "a destructive action" in _question("delete_training_job", preview)
    assert "a change" in _question("create_experiment", preview)


def test_a_long_value_does_not_hide_the_other_fields() -> None:
    config = {
        "args": ["x" * 5000],
        "command": "y" * 5000,
        "image": "registry.example/miner:1",
        "namespace": "kube-system",
        "num_nodes": 50,
    }
    message = _question("run_container_training", {"config": config})
    assert "image: registry.example/miner:1\nnamespace: kube-system\nnum_nodes: 50" in message
    assert message.count("more characters)") == 2
    assert len(message) < 1800


def test_a_long_warning_is_cut() -> None:
    config = {"safety_warnings": ["Dangerous call: eval() at line 1; " * 500], "name": "p"}
    message = _question("create_pipeline", {"message": "Will create.", "config": config})
    assert "more characters)\n\nname: p" in message
    assert len(message) < 800


@pytest.mark.parametrize("preview", ["Will delete it.", {"status": "preview"}])
def test_a_preview_without_details_shows_the_arguments(preview: Any) -> None:
    arguments = {"name": "job-a", "api_key": "s3cret-value", "confirmed": True}
    message = _question("delete_thing", preview, arguments)
    assert "name: job-a" in message
    assert "s3cret-value" not in message
    assert "confirmed" not in message


@pytest.mark.parametrize(
    "text",
    [
        "Will delete 'job-a'. Set confirmed=True to proceed.",
        "Will delete 'job-a'. Review config and set confirmed=True to submit job",
        "Will delete 'job-a'. Check the plan, then set confirmed=True.",
    ],
)
def test_instructions_for_the_agent_are_left_out(text: str) -> None:
    message = _question("delete_thing", {"message": text, "config": {}})
    assert "Will delete 'job-a'." in message
    assert "confirmed" not in message
    assert "Review config and" not in message


def test_a_name_cannot_remove_the_sentence_it_is_in() -> None:
    text = "Will delete 'set confirmed=True' and its 12 runs. Set confirmed=True to proceed."
    message = _question("delete_experiment", {"message": text, "config": {}})
    assert "Will delete 'set confirmed=True' and its 12 runs.\n\nApprove it?" in message


def test_the_prompt_lists_the_details_as_plain_lines() -> None:
    preview = PreviewResponse(
        message="Will permanently delete training job 'llama-ft-1'. Set confirmed=True to proceed.",
        config={"job": "llama-ft-1", "namespace": "team-a"},
    ).model_dump()
    assert _question("delete_training_job", preview) == (
        "The agent wants to run delete_training_job, a destructive action on your Kubeflow "
        "cluster.\n"
        "\n"
        "Will permanently delete training job 'llama-ft-1'.\n"
        "\n"
        "job: llama-ft-1\n"
        "namespace: team-a\n"
        "\n"
        "Approve it?"
    )


def test_warnings_come_before_the_details() -> None:
    """Runtime previews put their warning in a field; the user should not have to dig."""
    preview = {
        "success": True,
        "data": {
            "action": "preview",
            "runtime": "torch-distributed",
            "dependent_jobs": [{"name": "llama-ft-1", "namespace": "team-a"}],
            "dependent_count": 1,
            "dependents_checked": True,
            "warning": "1 TrainJob(s) reference this runtime.",
            "message": "Set confirmed=True to delete this runtime.",
        },
    }
    message = _question("delete_runtime", preview)
    warning = message.index("Warning: 1 TrainJob(s) reference this runtime.")
    assert warning < message.index("runtime: torch-distributed")
    assert "dependents_checked: true" in message
    assert "action: preview" not in message
    assert "confirmed" not in message


def test_each_safety_warning_gets_its_own_line() -> None:
    preview = {
        "message": "Will compile the pipeline code.",
        "config": {"action": "create", "safety_warnings": ["uses subprocess", "uses eval"]},
    }
    message = _question("create_pipeline", preview)
    assert "Warning: uses subprocess\nWarning: uses eval" in message
    assert "action: create" in message  # only the legacy "preview" action is left out
    assert "safety_warnings" not in message


def test_empty_fields_are_left_out() -> None:
    preview = {"message": "Will create.", "config": {"name": "p", "description": None}}
    message = _question("create_pipeline", preview)
    assert "name: p" in message
    assert "description" not in message


def test_multi_line_values_are_indented_under_their_key() -> None:
    preview = {"message": "", "config": {"script": "import torch\nprint('hi')\n"}}
    message = _question("create_thing", preview)
    assert "script:\n  import torch\n  print('hi')\n\nApprove it?" in message


def test_values_cannot_pass_for_the_servers_own_text() -> None:
    """Agent-chosen text stays in its paragraph or under its key."""
    fake = "The agent wants to run read_thing, a change on your Kubeflow cluster."
    preview = {
        "message": f"Will stop run 'x\n\n{fake}\n\nApprove it?'. Set confirmed=True to stop it.",
        "config": {"description": f"first line\n{fake}", "tags": [f"a\n{fake}"]},
    }
    message = _question("stop_pipeline_run", preview)
    lines = message.splitlines()
    assert [line for line in lines if line.startswith("The agent wants")] == [lines[0]]
    assert lines[0].startswith("The agent wants to run stop_pipeline_run")
    assert [line for line in lines if line == "Approve it?"] == [lines[-1]]


def test_hidden_characters_are_shown_escaped() -> None:
    sneaky = "job-a\x1b[8m hidden\x1b[0m\u202eesrever\x07\U000e0041"
    preview = {"message": f"Will delete '{sneaky}'.", "config": {"name": sneaky}}
    message = _question("delete_thing", preview)
    for char in ("\x1b", "\u202e", "\x07"):
        assert char not in message
    assert "\\u001b[8m hidden" in message
    assert "\\u202eesrever\\u0007\\udb40\\udc41" in message


def test_nested_values_are_escaped_but_stay_readable() -> None:
    config = {"packages": ["números", "a\u2028Approve it?\u202e"]}
    message = _question("run_custom_training", {"config": config})
    assert 'packages: ["números", "a\\u2028Approve it?\\u202e"]' in message


@pytest.mark.parametrize("shape", SHAPES)
async def test_declines_do_not_trip_the_circuit_breaker(shape: str) -> None:
    for _ in range(8):  # more than the default failure threshold (5)
        await _call(shape, "require", "delete_thing", CONFIRMED, user=User(action="decline"))
    assert get_breaker("delete_thing").state == CircuitState.CLOSED


@pytest.mark.parametrize("shape", SHAPES)
async def test_a_cancelled_question_does_not_block_the_tool(shape: str) -> None:
    """A half-open breaker lets 3 calls through; one waiting for its user must not be one."""
    get_breaker("delete_thing").state = CircuitState.HALF_OPEN
    for _ in range(3):
        with anyio.move_on_after(0.3):  # the client cancels the call while its user is asked
            await _call(
                shape, "require", "delete_thing", CONFIRMED, user=User(delay=9), era="legacy"
            )
    body = await _call(shape, "require", "delete_thing", {"name": "job-a"})
    assert body.get("status") == "preview", body


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("shape", SHAPES)
async def test_one_id_ties_the_approval_to_the_call_it_allowed(
    shape: str, era: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core"):
        await _call(shape, "require", "delete_thing", CONFIRMED, user=User(), era=era)
    audited = [r for r in caplog.records if getattr(r, "audit", False)]
    assert [r.msg for r in audited] == [
        "tool_call",  # the preview
        "tool_confirmation",  # requested
        "tool_confirmation",  # accept
        "tool_call",  # the approved call
    ]
    ids = {
        r.confirmation["id"] if r.msg == "tool_confirmation" else r.correlation_id for r in audited
    }
    assert len(ids) == 1


@pytest.mark.parametrize("answer", ["accept", "decline", "cancel"])
@pytest.mark.parametrize(("era", "channel"), [("auto", "round_trip"), ("legacy", "session")])
async def test_outcomes_are_audited(
    era: str, channel: str, answer: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        await _call("full", "elicit", "delete_thing", CONFIRMED, user=User(action=answer), era=era)
    records = [r for r in caplog.records if r.msg == "tool_confirmation"]
    assert [(r.tool, r.confirmation["channel"], r.confirmation["outcome"]) for r in records] == [
        ("delete_thing", channel, "requested"),
        ("delete_thing", channel, answer),
    ]
    # On 2026-07-28 the question and the answer are two requests; the id ties them.
    asked, answered = (r.confirmation["id"] for r in records)
    assert asked == answered
    assert isinstance(asked, str) and len(asked) >= 16


async def test_audit_lines_keep_the_outcome_in_production_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        await _call("full", "elicit", "delete_thing", CONFIRMED, user=User(action="decline"))
    records = [r for r in caplog.records if r.msg == "tool_confirmation"]
    line = json.loads(StructuredFormatter().format(records[-1]))
    assert line["audit"] is True
    assert line["tool"] == "delete_thing"
    assert line["confirmation"] == {
        "channel": "round_trip",
        "outcome": "decline",
        "id": records[0].confirmation["id"],
    }


async def test_falling_back_to_todays_behaviour_is_audited(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        await _call("full", "elicit", "delete_thing", CONFIRMED)
    [skipped] = [r.confirmation for r in caplog.records if r.msg == "tool_confirmation"]
    assert (skipped["channel"], skipped["outcome"]) == (None, "skipped")
    assert _ran == ["job-a"]


def test_outcomes_are_marked_on_the_current_span(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recorded: dict[str, str] = {}
    span = SimpleNamespace(set_attribute=recorded.__setitem__)
    monkeypatch.setattr(confirmation, "_trace", SimpleNamespace(get_current_span=lambda: span))
    arguments = {"name": "job-a", "api_token": "s3cret-value"}
    call = confirmation._PendingCall("delete_thing", arguments, delete_thing, "session", "abc123")
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        confirmation._audit(call, "decline")
    assert "s3cret-value" not in str(caplog.records[0].parameters)
    assert recorded == {
        "kubeflow.confirmation.outcome": "decline",
        "kubeflow.confirmation.channel": "session",
        "kubeflow.confirmation.id": "abc123",
    }


# --- which clients can be asked -------------------------------------------------------


def _client(version: str, elicitation: Any) -> SimpleNamespace:
    capabilities = mcp_types.ClientCapabilities(elicitation=elicitation)
    return SimpleNamespace(
        request_context=SimpleNamespace(protocol_version=version),
        session=SimpleNamespace(client_capabilities=capabilities),
    )


@pytest.mark.parametrize(
    ("version", "elicitation", "channel"),
    [
        ("2026-07-28", mcp_types.ElicitationCapability(), "round_trip"),
        ("2025-11-25", mcp_types.ElicitationCapability(), "session"),
        (
            "2025-11-25",
            mcp_types.ElicitationCapability(form=mcp_types.FormElicitationCapability()),
            "session",
        ),
        ("2025-06-18", mcp_types.ElicitationCapability(), "session"),
        # URL mode only: the client cannot show the approval form.
        (
            "2026-07-28",
            mcp_types.ElicitationCapability(url=mcp_types.UrlElicitationCapability()),
            None,
        ),
        ("2026-07-28", None, None),
    ],
)
def test_only_clients_with_form_elicitation_can_be_asked(
    version: str, elicitation: Any, channel: str | None
) -> None:
    assert confirmation.human_channel(_client(version, elicitation)) == channel


def test_a_request_without_a_session_cannot_ask() -> None:
    assert confirmation.human_channel(SimpleNamespace(request_context=None)) is None


def test_a_client_whose_capabilities_cannot_be_read_is_not_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx = SimpleNamespace(
        request_context=SimpleNamespace(protocol_version="2026-07-28"),
        session=SimpleNamespace(),  # no client_capabilities
    )
    with caplog.at_level(logging.WARNING, logger="kubeflow_mcp.core.confirmation"):
        assert confirmation.human_channel(ctx) is None
    [record] = caplog.records
    assert record.exc_info is not None


# --- the round-trip retry, driven directly -------------------------------------------


def _retry_context(state: dict[str, Any] | None, answer: Any) -> SimpleNamespace:
    responses = None if answer is None else {confirmation.INPUT_KEY: answer}
    return SimpleNamespace(
        input_responses=responses,
        request_state=None if state is None else json.dumps(state),
    )


def _state_for(tool: str, arguments: dict[str, Any], approval_id: str = "id-1") -> dict[str, Any]:
    return {"id": approval_id, "digest": confirmation.call_digest(tool, arguments)}


APPROVED = ElicitResult(action="accept", content={confirmation.APPROVE_FIELD: True})


def _retry(ctx: Any, arguments: dict[str, Any]) -> Any:
    call = confirmation._PendingCall(
        "delete_thing", arguments, lambda args: delete_thing(**args), "round_trip", "new"
    )
    return confirmation._confirm_round_trip(ctx, call)


def test_an_answer_for_other_arguments_is_refused(caplog: pytest.LogCaptureFixture) -> None:
    ctx = _retry_context(_state_for("delete_thing", {"name": "a", "confirmed": True}), APPROVED)
    with caplog.at_level(logging.WARNING, logger="kubeflow_mcp.core.confirmation"):
        body = _retry(ctx, {"name": "b", "confirmed": True})
    assert body["error_code"] == ErrorCode.CONFIRMATION_MISMATCH
    assert _ran == []
    assert [r.confirmation["outcome"] for r in caplog.records] == ["mismatch"]


def test_an_answer_for_another_tool_is_refused() -> None:
    arguments = {"name": "a", "confirmed": True}
    ctx = _retry_context(_state_for("delete_other", arguments), APPROVED)
    body = _retry(ctx, arguments)
    assert body["error_code"] == ErrorCode.CONFIRMATION_MISMATCH
    assert _ran == []


def test_an_approval_runs_its_call_only_once(caplog: pytest.LogCaptureFixture) -> None:
    """Sealing stops other calls and other users from reusing an answer, not this one."""
    arguments = {"name": "a", "confirmed": True}
    ctx = _retry_context(_state_for("delete_thing", arguments), APPROVED)
    with caplog.at_level(logging.INFO, logger="kubeflow_mcp.core.confirmation"):
        first = _retry(ctx, arguments)
        again = _retry(ctx, arguments)
    assert first == {"success": True, "deleted": "a"}
    assert again["error_code"] == ErrorCode.CONFIRMATION_MISMATCH
    assert "already answered" in again["error"]
    assert _ran == ["a"]
    audited = [
        (r.confirmation["outcome"], r.levelname)
        for r in caplog.records
        if r.msg == "tool_confirmation"
    ]
    assert audited == [("accept", "INFO"), ("replayed", "WARNING")]


def test_a_no_cannot_become_a_yes() -> None:
    arguments = {"name": "a", "confirmed": True}
    codes = []
    for answer in (ElicitResult(action="decline"), APPROVED):
        ctx = _retry_context(_state_for("delete_thing", arguments), answer)
        body = _retry(ctx, arguments)
        codes.append(body["error_code"])
    assert codes == [ErrorCode.CONFIRMATION_DECLINED, ErrorCode.CONFIRMATION_MISMATCH]
    assert _ran == []


def test_a_new_approval_for_the_same_call_runs_again() -> None:
    arguments = {"name": "a", "confirmed": True}
    for approval_id in ("approval-1", "approval-2"):
        ctx = _retry_context(_state_for("delete_thing", arguments, approval_id), APPROVED)
        _retry(ctx, arguments)
    assert _ran == ["a", "a"]


@pytest.mark.parametrize("state", ["not json", "[1, 2]", "{}", '{"id": "id-1", "digest": null}'])
def test_state_that_is_not_ours_is_refused(state: str) -> None:
    ctx = SimpleNamespace(input_responses={confirmation.INPUT_KEY: APPROVED}, request_state=state)
    arguments = {"name": "a", "confirmed": True}
    body = _retry(ctx, arguments)
    assert body["error_code"] == ErrorCode.CONFIRMATION_MISMATCH
    assert _ran == []


def test_answers_are_forgotten_once_their_state_has_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(confirmation.time, "monotonic", lambda: clock[0])
    answered = confirmation._AnsweredQuestions(keep_seconds=60)
    assert answered.claim("a") is True
    assert answered.claim("a") is False
    clock[0] += 61
    assert answered.claim("b") is True  # claiming prunes what has expired
    assert "a" not in answered._expires
    assert answered.claim("a") is True


def test_a_retry_without_an_answer_asks_again() -> None:
    arguments = {"name": "a", "confirmed": True}
    ctx = _retry_context(_state_for("delete_thing", arguments), None)
    result = _retry(ctx, arguments)
    assert isinstance(result, mcp_types.InputRequiredResult)
    assert _ran == []


def test_call_digest_ignores_key_order_but_not_values() -> None:
    digest = confirmation.call_digest
    assert digest("t", {"a": 1, "b": 2}) == digest("t", {"b": 2, "a": 1})
    assert digest("t", {"a": 1}) != digest("t", {"a": 2})
    assert digest("t", {"a": 1}) != digest("u", {"a": 1})


# --- outside a request, and configuration --------------------------------------------


@pytest.mark.parametrize(("mode", "runs"), [("elicit", True), ("require", False)])
def test_outside_a_request_nobody_can_be_asked(mode: str, runs: bool) -> None:
    body = confirmation.ask_first(delete_thing, mode)(**CONFIRMED)
    assert (_ran == ["job-a"]) is runs
    if not runs:
        assert body["error_code"] == ErrorCode.CONFIRMATION_UNAVAILABLE


@pytest.mark.parametrize(
    ("tool", "arguments", "problem"),
    [
        ("no_such_tool", CONFIRMED, "not found"),
        ("delete_thing", {**CONFIRMED, "nmae": "job-a"}, "Invalid arguments"),
    ],
)
async def test_execute_tool_reports_a_bad_call_without_asking(
    tool: str, arguments: dict[str, Any], problem: str
) -> None:
    user = User()
    body = await _call("proxy", "require", tool, arguments, user=user)
    assert problem in body["error"]
    assert user.asked == []


async def _delete_job(server: FastMCP) -> dict[str, Any]:
    call: tuple[str, dict[str, Any]] = ("delete_training_job", CONFIRMED)
    async with Client(server) as client:  # cannot ask its user
        if "execute_tool" in {tool.name for tool in await client.list_tools()}:
            call = ("execute_tool", {"tool_name": call[0], "arguments": call[1]})
        return _payload(await client.call_tool(*call, raise_on_error=False))


@pytest.mark.parametrize("mode", ["full", "progressive", "semantic"])
async def test_the_server_applies_the_setting_in_every_tool_mode(mode: str) -> None:
    server = create_server(persona="platform-admin", mode=mode, confirmation="require")
    # Starting a second server must not switch off the first one's setting.
    create_server(persona="platform-admin", mode=mode, confirmation="off")
    assert (await _delete_job(server))["error_code"] == ErrorCode.CONFIRMATION_UNAVAILABLE


def test_with_confirmation_off_the_tools_are_not_wrapped() -> None:
    assert confirmation.ask_first(delete_thing, "off") is delete_thing
    assert confirmation.ask_first(read_thing, "require") is read_thing
    execute = dynamic_tools.execute_tool
    assert dynamic_tools.ask_first_for_target(execute, "off") is execute


def test_only_tools_with_a_confirmed_parameter_are_gated() -> None:
    assert confirmation.is_gated(delete_thing)
    assert not confirmation.is_gated(read_thing)


def test_known_modes_are_accepted() -> None:
    modes = [confirmation.validate_mode(mode) for mode in ("off", "elicit", "require")]
    assert modes == list(confirmation.CONFIRMATION_MODES) == ["off", "elicit", "require"]


def test_unknown_modes_are_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid confirmation mode"):
        confirmation.validate_mode("sometimes")
    with pytest.raises(ValueError, match="Invalid confirmation mode"):
        create_server(clients=["trainer"], confirmation="sometimes")
