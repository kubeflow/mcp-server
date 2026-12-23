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

"""Ask the user, not the agent, before a mutating tool runs.

The confirm gate (docs/design/mutation-safety.md) previews a mutation when
``confirmed=False`` and runs it when ``confirmed=True``. Nothing checks that a
person saw the preview: in #311, asked to delete a job, a 3B model called
``delete_training_job`` with ``confirmed=True`` first in 5 of 5 runs. With human
confirmation on, a ``confirmed=True`` call to a mutating tool is shown to the user
through MCP elicitation before it runs:

* MCP 2026-07-28 connections use the multi-round-trip pattern (SEP-2322). The
  call returns an ``InputRequiredResult``; the client asks its user and retries
  the same call with the answer. The SDK seals ``request_state`` and binds it to
  the tool and its arguments (and to the caller on authenticated transports), so
  a retry cannot carry state this server did not mint. Each question takes one
  answer per process.
* Older connections that declared elicitation use ``ctx.elicit()`` over the
  session's back-channel, with the same time limit.

Modes (``server.confirmation`` in the config file, ``KUBEFLOW_MCP_CONFIRMATION``,
``--confirmation``):

* ``off``: today's behaviour; the agent's ``confirmed=True`` is enough.
* ``elicit``: ask the user when the client can, else keep today's behaviour.
* ``require``: ask the user; refuse the call when the client cannot ask.

The step sits in front of the audited tool and makes the two calls an agent would:
``confirmed=False``, which never writes (Tier 1 safety judges), for the preview the
user is shown, and ``confirmed=True`` once they approve. Both are rate limited,
audited and counted by the circuit breaker as usual, and none of that is held while
the user decides.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import anyio
import anyio.from_thread
from fastmcp.server.dependencies import get_context
from fastmcp.server.elicitation import get_elicitation_schema
from mcp import types as mcp_types
from mcp.types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError
from kubeflow_mcp.core.logging import share_correlation_id
from kubeflow_mcp.core.policy import DESTRUCTIVE_TOOLS
from kubeflow_mcp.core.security import mask_sensitive_data

try:
    from opentelemetry import trace as _trace
except ImportError:  # pragma: no cover - tracing is optional
    _trace = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ConfirmationMode = Literal["off", "elicit", "require"]
CONFIRMATION_MODES: tuple[ConfirmationMode, ...] = get_args(ConfirmationMode)

Channel = Literal["round_trip", "session"]
# What an audit line records. Log searches and alerts match on these values.
Outcome = Literal[
    "requested",
    "skipped",
    "unavailable",
    "busy",
    "timeout",
    "failed",
    "mismatch",
    "replayed",
    "accept",
    "decline",
    "cancel",
]
# Outcomes an operator should look at: the user could not be asked, or an answer was
# refused (it was for another call, or a second one). They are logged at WARNING, the
# others at INFO.
_WARNING_OUTCOMES: frozenset[Outcome] = frozenset(
    {"unavailable", "busy", "failed", "mismatch", "replayed"}
)

# Key of the single elicitation this module adds to an InputRequiredResult.
INPUT_KEY = "kubeflow_mcp_confirmation"
# Name of the boolean the user ticks in the form.
APPROVE_FIELD = "approve"
# How long the user has to answer. It matches the lifetime of the SDK's sealed
# request state (600 s by default), so both channels give the user the same time.
ANSWER_TIMEOUT_SECONDS = 600.0
# On the older channel each call that waits for an answer holds a worker thread, and
# AnyIO's default pool has 40, so only this many calls wait at once.
MAX_WAITING_APPROVALS = 10
_MAX_DETAILS_CHARS = 1500  # all fields together
_MAX_TEXT_CHARS = 500  # the preview's message, and each warning
# Preview messages end with an instruction for the agent ("Set confirmed=True to
# submit."), which the user does not need. Only plain words match, so a name in the
# message cannot make the sentence it is quoted in disappear.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_FOR_THE_AGENT = re.compile(r"[\w ,]*\bset confirmed=True\b[\w ]*[.!]?", re.IGNORECASE)
# Preview fields that hold warnings ("warning", "safety_warnings") are shown as text.
_WARNING_KEY = re.compile(r"(^|_)warnings?$")


class Approval(BaseModel):
    """The form the user fills in. It starts unticked, so only a deliberate tick approves."""

    approve: bool = Field(default=False, title="Approve", description="Run this action now.")


@dataclass(frozen=True)
class _PendingCall:
    """A confirmed call that needs its user's approval."""

    tool: str
    arguments: dict[str, Any]
    run: Callable[[dict[str, Any]], Any]
    channel: Channel | None
    # Also the correlation ID of the calls this step makes: one search finds the preview, the
    # question, the answer and the approved call, which on 2026-07-28 span two requests.
    id: str | None


class _AnsweredQuestions:
    """Questions this process has an answer to, so only the first answer counts.

    MCP leaves single use to the server: sealing bounds a replay to one call (and,
    on authenticated transports, one caller) and the state's lifetime, but not to
    one use (basic/patterns/mrtr). An id is kept until the sealed state that carries
    it has expired. Replicas do not share this record.
    """

    def __init__(self, keep_seconds: float) -> None:
        self._keep_seconds = keep_seconds
        self._expires: dict[str, float] = {}
        self._lock = threading.Lock()

    def claim(self, approval_id: str) -> bool:
        """Record ``approval_id`` as answered. Return ``False`` if it already was."""
        now = time.monotonic()
        with self._lock:
            for expired in [key for key, until in self._expires.items() if until <= now]:
                del self._expires[expired]
            if approval_id in self._expires:
                return False
            self._expires[approval_id] = now + self._keep_seconds
            return True


# A minute longer than the state's lifetime, to cover clock skew.
_answered = _AnsweredQuestions(ANSWER_TIMEOUT_SECONDS + 60)
_waiting = threading.BoundedSemaphore(MAX_WAITING_APPROVALS)


def validate_mode(mode: str) -> ConfirmationMode:
    """Return ``mode`` if it is a known confirmation mode, else raise ``ValueError``."""
    for known in CONFIRMATION_MODES:
        if mode == known:
            return known
    raise ValueError(
        f"Invalid confirmation mode '{mode}'. Must be one of: {', '.join(CONFIRMATION_MODES)}"
    )


def is_gated(func: Callable[..., Any]) -> bool:
    """Report whether a tool is behind the confirm gate (it takes ``confirmed``)."""
    return "confirmed" in inspect.signature(func).parameters


def ask_first(func: Callable[..., Any], mode: ConfirmationMode) -> Callable[..., Any]:
    """Put the approval step in front of a tool, or return the tool if it needs none."""
    if mode == "off" or not is_gated(func):
        return func

    @functools.wraps(func)
    def wrapper(**arguments: Any) -> Any:
        return confirm_call(func.__name__, arguments, lambda args: func(**args), mode)

    return wrapper


def confirm_call(
    tool_name: str,
    arguments: dict[str, Any],
    run: Callable[[dict[str, Any]], Any],
    mode: ConfirmationMode,
) -> Any:
    """Run a gated tool call, asking the user first if it is a confirmed one.

    Args:
        tool_name: The tool the agent called (the inner tool for ``execute_tool``).
        arguments: The validated arguments, ``confirmed`` included.
        run: Calls the tool with the given arguments.
        mode: ``elicit`` or ``require``.

    Returns:
        The tool's result, an ``InputRequiredResult`` (the user has not answered
        yet), or a ``ToolError`` payload when the call did not run.
    """
    if not arguments.get("confirmed"):  # the same test as in the tools
        return run(arguments)

    ctx = _current_context()
    call = _PendingCall(tool_name, arguments, run, human_channel(ctx), str(uuid.uuid4()))
    with share_correlation_id(call.id):
        if call.channel == "round_trip":
            return _confirm_round_trip(ctx, call)
        if call.channel == "session":
            return _confirm_session(ctx, call)
        if mode == "require":
            return _refuse(
                call,
                "unavailable",
                ErrorCode.CONFIRMATION_UNAVAILABLE,
                f"{tool_name} needs the user's approval, but this client cannot ask its "
                "user (it did not declare MCP elicitation).",
                "Use an MCP client that supports elicitation, or ask the server operator "
                "about the server.confirmation setting.",
            )
        _audit(call, "skipped")
        return run(arguments)


def human_channel(ctx: Any) -> Channel | None:
    """Return how this request can reach the user, or ``None`` when it cannot.

    A client can ask its user only when it declared form-mode elicitation: once at
    initialization before 2026-07-28, on every request since.
    """
    if ctx is None:
        return None
    try:
        request_context = ctx.request_context
        if request_context is None:
            return None
        version = request_context.protocol_version
        elicitation = getattr(ctx.session.client_capabilities, "elicitation", None)
    except (AttributeError, RuntimeError):
        # Not expected inside a request. The client is treated as unable to ask:
        # ``elicit`` runs the call as before and ``require`` refuses it.
        logger.warning(
            "Could not read the client's elicitation capability; treating it as unable to ask",
            exc_info=True,
        )
        return None
    # An empty elicitation capability means form mode (MCP 2025-11-25). A client that
    # declares URL mode only cannot show the approval form.
    if elicitation is None or (elicitation.form is None and elicitation.url is not None):
        return None
    return "round_trip" if version in MODERN_PROTOCOL_VERSIONS else "session"


def build_message(tool_name: str, preview: Any, arguments: dict[str, Any]) -> str:
    """Describe the pending call for the user, from the tool's own preview.

    The first line is always the server's. What the agent chose (names,
    descriptions, scripts) appears inside the preview's sentences, which are kept to
    one paragraph, or as values under their keys; multi-line values are indented.
    Control and format characters are shown escaped, so a value cannot hide text or
    reorder it on screen, and a long value is cut without hiding the other fields.
    A preview without details is shown with the call's arguments instead.
    """
    kind = "a destructive action" if tool_name in DESTRUCTIVE_TOOLS else "a change"
    preview = preview if isinstance(preview, dict) else {}
    # Runtime previews still use the legacy shape: "data" with {"action": "preview"}.
    details = next(
        (preview[key] for key in ("config", "data") if isinstance(preview.get(key), dict)),
        arguments,
    )
    message = preview.get("message") or details.get("message")
    details = mask_sensitive_data(
        {
            key: value
            for key, value in details.items()
            if key not in ("message", "confirmed") and (key, value) != ("action", "preview")
        }
    )
    parts = [
        f"The agent wants to run {tool_name}, {kind} on your Kubeflow cluster.",
        _sentences_for_people(message),
        "\n".join(f"Warning: {_short_line(warning)}" for warning in _warnings(details)),
        _render_details({k: v for k, v in details.items() if not _WARNING_KEY.search(k)}),
        "Approve it?",
    ]
    return "\n\n".join(part for part in parts if part)


def call_digest(tool_name: str, arguments: dict[str, Any]) -> str:
    """Hash a call, so an answer is used only for the exact call it approved."""
    canonical = json.dumps({"tool": tool_name, "arguments": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _confirm_round_trip(ctx: Any, call: _PendingCall) -> Any:
    """2026-07-28: ask through an InputRequiredResult and act on the client's retry."""
    digest = call_digest(call.tool, call.arguments)
    answer = (ctx.input_responses or {}).get(INPUT_KEY)
    if answer is None or ctx.request_state is None:
        preview = call.run({**call.arguments, "confirmed": False})
        if _is_error(preview):
            return preview
        _audit(call, "requested")
        message = build_message(call.tool, preview, call.arguments)
        return mcp_types.InputRequiredResult(
            input_requests={INPUT_KEY: _elicit_request(message)},
            request_state=json.dumps({"id": call.id, "digest": digest}),
        )

    question = _read_state(ctx.request_state)
    call = replace(call, id=question.get("id"))
    if question.get("digest") != digest:
        return _refuse(
            call,
            "mismatch",
            ErrorCode.CONFIRMATION_MISMATCH,
            f"The user's answer was for a different call than this {call.tool} call.",
            "Call the tool again; the user will be asked again.",
        )
    if not _answered.claim(question["id"]):
        return _refuse(
            call,
            "replayed",
            ErrorCode.CONFIRMATION_MISMATCH,
            f"The user already answered this question about {call.tool}.",
            "If the user still wants it, call the tool again; they will be asked again.",
        )
    content = getattr(answer, "content", None)
    approved = isinstance(content, dict) and content.get(APPROVE_FIELD) is True
    # The question went out in another request; log its answer and the run under the same ID.
    with share_correlation_id(question["id"]):
        return _act_on(call, getattr(answer, "action", None), approved)


def _confirm_session(ctx: Any, call: _PendingCall) -> Any:
    """Before 2026-07-28: ask with ctx.elicit() while this call waits."""
    preview = call.run({**call.arguments, "confirmed": False})
    if _is_error(preview):
        return preview
    message = build_message(call.tool, preview, call.arguments)
    if not _waiting.acquire(blocking=False):
        return _refuse(
            call,
            "busy",
            ErrorCode.CONFIRMATION_FAILED,
            f"Too many approval requests are already waiting for an answer, so {call.tool} "
            "was not sent to the user.",
            "Ask the user to answer the open approval requests, then try again.",
        )
    _audit(call, "requested")

    async def ask() -> Any:
        # The tool's worker thread waits for the answer, so the wait has a limit.
        with anyio.fail_after(ANSWER_TIMEOUT_SECONDS):
            return await ctx.elicit(message, response_type=Approval)

    try:
        # Sync tools run in an AnyIO worker thread; the elicitation runs on the loop.
        answer = anyio.from_thread.run(ask)
    except TimeoutError:
        return _refuse(
            call,
            "timeout",
            ErrorCode.CONFIRMATION_FAILED,
            f"The user did not answer the approval request for {call.tool} in time.",
            "Ask the user whether to try again.",
        )
    except Exception as exc:  # noqa: BLE001 - any failure to ask must fail closed
        return _refuse(
            call,
            "failed",
            ErrorCode.CONFIRMATION_FAILED,
            f"Could not get the user's approval for {call.tool} ({type(exc).__name__}).",
            "Ask the user whether to try again.",
            exc_info=True,
        )
    finally:
        _waiting.release()
    approved = getattr(getattr(answer, "data", None), APPROVE_FIELD, None) is True
    return _act_on(call, answer.action, approved)


def _act_on(call: _PendingCall, action: str | None, approved: bool) -> Any:
    """Run the call only if the user submitted the form with the box ticked."""
    if action == "accept" and approved:
        _audit(call, "accept")
        return call.run(call.arguments)
    return _refuse(
        call,
        "cancel" if action == "cancel" else "decline",
        ErrorCode.CONFIRMATION_DECLINED,
        f"The user did not approve {call.tool}.",
        "Tell the user the action did not run. Do not retry unless the user asks.",
    )


def _elicit_request(message: str) -> mcp_types.ElicitRequest:
    return mcp_types.ElicitRequest(
        params=mcp_types.ElicitRequestFormParams(
            message=message, requested_schema=get_elicitation_schema(Approval)
        )
    )


def _read_state(state: Any) -> dict[str, Any]:
    """The state sent with the question, or ``{}`` if this module did not write it."""
    try:
        question = json.loads(state)
    except (TypeError, ValueError):
        return {}
    return question if isinstance(question, dict) else {}


def _sentences_for_people(text: Any) -> str:
    """The preview's own sentences as one paragraph, without the ones for the agent."""
    if not isinstance(text, str):
        return ""
    sentences = _SENTENCE_END.split(" ".join(text.split()))
    return _short_line(" ".join(s for s in sentences if not _FOR_THE_AGENT.fullmatch(s)))


def _warnings(details: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for key, value in details.items():
        if _WARNING_KEY.search(key) and value:
            found.extend(map(str, value if isinstance(value, list | tuple) else [value]))
    return found


def _render_details(details: dict[str, Any]) -> str:
    """One ``key: value`` line per field, in a stable order; fields set to None are left out.

    When the text gets too long, the longest values are cut until all fit. Cutting the end
    off instead would let a long command hide the image or the namespace that sort after it.
    """
    fields = {k: _render_value(v) for k, v in sorted(details.items()) if v is not None}
    room = _MAX_DETAILS_CHARS
    longest = room
    sizes = sorted(len(text) for text in fields.values())
    for index, size in enumerate(sizes):
        share = room // (len(sizes) - index)
        if size > share:
            longest = share
            break
        room -= size
    return "\n".join(f"{_inline(key)}:{_cut(text, longest)}" for key, text in fields.items())


def _cut(text: str, longest: int) -> str:
    if len(text) <= longest:
        return text
    return f"{text[:longest].rstrip()}... ({len(text) - longest} more characters)"


def _render_value(value: Any) -> str:
    if not isinstance(value, str):
        return " " + _visible(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))
    lines = value.splitlines()
    if len(lines) > 1:
        # Multi-line text (a script, pipeline code) goes on its own indented lines.
        return "".join(f"\n  {_visible(line)}" for line in lines)
    return " " + _inline(value)


def _short_line(text: str) -> str:
    return _cut(_inline(text), _MAX_TEXT_CHARS)


def _inline(text: str) -> str:
    """``text`` on one line, with its hidden characters shown escaped."""
    return _visible(" ".join(text.splitlines()))


def _visible(text: str) -> str:
    """Escape control, format and line-break characters (terminal escapes, bidi overrides)."""
    return "".join(
        json.dumps(char)[1:-1]
        if char != "\t" and unicodedata.category(char) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        else char
        for char in text
    )


def _current_context() -> Any:
    try:
        return get_context()
    except RuntimeError:  # called outside an MCP request, e.g. from a unit test
        return None


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and ("error" in result or "error_code" in result)


def _refuse(
    call: _PendingCall,
    outcome: Outcome,
    code: str,
    message: str,
    hint: str,
    *,
    exc_info: bool = False,
) -> dict[str, Any]:
    """Audit why the call does not run and tell the agent."""
    _audit(call, outcome, exc_info=exc_info)
    error = ToolError(error=f"{message} Nothing was changed.", error_code=code, hint=hint)
    return {**error.model_dump(), "tool": call.tool}


def _audit(call: _PendingCall, outcome: Outcome, *, exc_info: bool = False) -> None:
    """Log the confirmation step and mark it on the current span.

    ``exc_info`` adds the traceback of the exception being handled to the log line;
    the agent never sees it.
    """
    confirmation = {"channel": call.channel, "outcome": outcome, "id": call.id}
    logger.log(
        logging.WARNING if outcome in _WARNING_OUTCOMES else logging.INFO,
        "tool_confirmation",
        extra={
            "audit": True,
            "tool": call.tool,
            "parameters": mask_sensitive_data(call.arguments),
            "confirmation": confirmation,
        },
        exc_info=exc_info,
    )
    if _trace is not None:
        span = _trace.get_current_span()
        for key, value in confirmation.items():
            if value is not None:
                span.set_attribute(f"kubeflow.confirmation.{key}", value)
