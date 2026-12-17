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
  a retry cannot carry state this server did not mint. An approval runs its call
  at most once per process.
* Older connections that declared elicitation use ``ctx.elicit()`` over the
  session's back-channel, with the same time limit.

Modes (``server.confirmation`` in the config file, ``KUBEFLOW_MCP_CONFIRMATION``,
``--confirmation``):

* ``off``: today's behaviour; the agent's ``confirmed=True`` is enough.
* ``elicit``: ask the user when the client can, else keep today's behaviour.
* ``require``: ask the user; refuse the call when the client cannot ask.

The question shown to the user comes from calling the tool with
``confirmed=False``, which never writes (Tier 1 safety judges).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import re
import secrets
import threading
import time
import unicodedata
from collections.abc import Callable
from typing import Any, Literal, get_args

import anyio
import anyio.from_thread
from fastmcp.server.elicitation import get_elicitation_schema
from mcp import types as mcp_types
from mcp.types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError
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
# The user's answer, as the audit records it.
Decision = Literal["accept", "decline", "cancel"]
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
# refused (it was for another call, or already used). They are logged at WARNING, the
# others at INFO.
_WARNING_OUTCOMES: frozenset[Outcome] = frozenset({"busy", "failed", "mismatch", "replayed"})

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
_STATE_VERSION = 2
_MAX_DETAILS_CHARS = 1500
# Preview messages end with an instruction for the agent ("Set confirmed=True to
# submit."); the user does not need it, so sentences that mention it are dropped.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Preview fields that hold warnings ("warning", "safety_warnings") are shown as text.
_WARNING_KEY = re.compile(r"(^|_)warnings?$")


class Approval(BaseModel):
    """The form the user fills in. It starts unticked, so only a deliberate tick approves."""

    approve: bool = Field(default=False, title="Approve", description="Run this action now.")


class _UsedApprovals:
    """Approvals this process has acted on, so each one runs its call at most once.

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
        """Record ``approval_id`` as used. Return ``False`` if it was used before."""
        now = time.monotonic()
        with self._lock:
            for expired in [key for key, until in self._expires.items() if until <= now]:
                del self._expires[expired]
            if approval_id in self._expires:
                return False
            self._expires[approval_id] = now + self._keep_seconds
            return True

    def clear(self) -> None:
        with self._lock:
            self._expires.clear()


# A minute longer than the state's lifetime, to cover clock skew.
_used_approvals = _UsedApprovals(ANSWER_TIMEOUT_SECONDS + 60)
_waiting = threading.BoundedSemaphore(MAX_WAITING_APPROVALS)


def validate_mode(mode: str) -> ConfirmationMode:
    """Return ``mode`` if it is a known confirmation mode, else raise ``ValueError``."""
    for known in CONFIRMATION_MODES:
        if mode == known:
            return known
    raise ValueError(
        f"Invalid confirmation mode '{mode}'. Must be one of: {', '.join(CONFIRMATION_MODES)}"
    )


@functools.cache
def is_gated(func: Callable[..., Any]) -> bool:
    """Report whether a tool is behind the confirm gate (it takes ``confirmed``)."""
    try:
        return "confirmed" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def is_input_required(result: Any) -> bool:
    """Report whether a tool result asks the client for input instead of answering."""
    return isinstance(result, mcp_types.InputRequiredResult)


def confirm_call(
    tool_name: str,
    arguments: dict[str, Any],
    run: Callable[[dict[str, Any]], Any],
    mode: ConfirmationMode,
) -> Any:
    """Run a gated tool call, asking the user first when ``mode`` says so.

    Args:
        tool_name: The tool the agent called (the inner tool for ``execute_tool``).
        arguments: The validated arguments, ``confirmed`` included.
        run: Calls the tool with the given arguments.
        mode: One of ``CONFIRMATION_MODES``.

    Returns:
        The tool's result, an ``InputRequiredResult`` (the user has not answered
        yet), or a ``ToolError`` payload when the call did not run.
    """
    if mode == "off" or arguments.get("confirmed") is not True:
        return run(arguments)

    ctx = _current_context()
    channel = human_channel(ctx)
    if channel is None:
        if mode == "require":
            _audit(tool_name, None, "unavailable")
            return _error(
                tool_name,
                ErrorCode.CONFIRMATION_UNAVAILABLE,
                f"{tool_name} needs the user's approval, but this client cannot ask its "
                "user (it did not declare MCP elicitation). Nothing was changed.",
                "Use an MCP client that supports elicitation, or ask the server operator "
                "about the server.confirmation setting.",
            )
        _audit(tool_name, None, "skipped")
        return run(arguments)

    if channel == "round_trip":
        return _confirm_round_trip(ctx, tool_name, arguments, run)
    return _confirm_session(ctx, tool_name, arguments, run)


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


def build_message(tool_name: str, preview: Any) -> str:
    """Describe the pending call for the user, from the tool's own preview.

    The first line is always the server's. What the agent chose (names,
    descriptions, scripts) appears inside the preview's sentences, which are kept to
    one paragraph, or as values under their keys; multi-line values are indented.
    Control and format characters are shown escaped, so a value cannot hide text or
    reorder it on screen.
    """
    kind = "a destructive action" if tool_name in DESTRUCTIVE_TOOLS else "a change"
    parts = [f"The agent wants to run {tool_name}, {kind} on your Kubeflow cluster."]
    if isinstance(preview, dict):
        data = preview.get("data") if isinstance(preview.get("data"), dict) else {}
        sentences = _sentences_for_people(preview.get("message") or data.get("message"))
        if sentences:
            parts.append(sentences)
        details = preview.get("config") if isinstance(preview.get("config"), dict) else data
        details = mask_sensitive_data(
            {
                key: value
                for key, value in details.items()
                # Legacy runtime previews say {"action": "preview"}; other actions matter.
                if key != "message" and not (key == "action" and value == "preview")
            }
        )
        warnings = _warnings(details)
        if warnings:
            parts.append("\n".join(f"Warning: {_inline(warning)}" for warning in warnings))
        rendered = _render_details(
            {key: value for key, value in details.items() if not _WARNING_KEY.search(key)}
        )
        if rendered:
            parts.append(rendered)
    parts.append("Approve it?")
    return "\n\n".join(parts)


def call_digest(tool_name: str, arguments: dict[str, Any]) -> str:
    """Hash a call, so an answer is used only for the exact call it approved."""
    canonical = json.dumps({"tool": tool_name, "arguments": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _confirm_round_trip(
    ctx: Any, tool_name: str, arguments: dict[str, Any], run: Callable[[dict[str, Any]], Any]
) -> Any:
    """2026-07-28: ask through an InputRequiredResult and act on the client's retry."""
    digest = call_digest(tool_name, arguments)
    answers = ctx.input_responses
    state = ctx.request_state
    answer = answers.get(INPUT_KEY) if answers else None

    if answer is None or state is None:
        preview = run({**arguments, "confirmed": False})
        if _is_error(preview):
            return preview
        approval_id = _new_approval_id()
        _audit(tool_name, "round_trip", "requested", approval_id)
        return mcp_types.InputRequiredResult(
            input_requests={INPUT_KEY: _elicit_request(build_message(tool_name, preview))},
            request_state=json.dumps(
                {"v": _STATE_VERSION, "id": approval_id, "tool": tool_name, "digest": digest}
            ),
        )

    minted = _read_state(state)
    approval_id = minted.get("id") if isinstance(minted.get("id"), str) else None
    if approval_id is None or minted.get("tool") != tool_name or minted.get("digest") != digest:
        _audit(tool_name, "round_trip", "mismatch", approval_id)
        return _error(
            tool_name,
            ErrorCode.CONFIRMATION_MISMATCH,
            f"The user's answer was for a different call than this {tool_name} call. "
            "Nothing was changed.",
            "Call the tool again; the user will be asked again.",
        )

    decision = _decision(answer)
    if decision == "accept" and not _used_approvals.claim(approval_id):
        _audit(tool_name, "round_trip", "replayed", approval_id)
        return _error(
            tool_name,
            ErrorCode.CONFIRMATION_MISMATCH,
            f"This approval for {tool_name} was already used. Nothing was changed.",
            "If the user still wants it, call the tool again; they will be asked again.",
        )
    return _act_on(tool_name, "round_trip", decision, arguments, run, approval_id)


def _confirm_session(
    ctx: Any, tool_name: str, arguments: dict[str, Any], run: Callable[[dict[str, Any]], Any]
) -> Any:
    """Before 2026-07-28: ask with ctx.elicit() while this call waits."""
    preview = run({**arguments, "confirmed": False})
    if _is_error(preview):
        return preview
    message = build_message(tool_name, preview)
    approval_id = _new_approval_id()
    if not _waiting.acquire(blocking=False):
        _audit(tool_name, "session", "busy", approval_id)
        return _error(
            tool_name,
            ErrorCode.CONFIRMATION_FAILED,
            f"Too many approval requests are already waiting for an answer, so {tool_name} "
            "was not sent to the user. Nothing was changed.",
            "Ask the user to answer the open approval requests, then try again.",
        )
    _audit(tool_name, "session", "requested", approval_id)

    async def ask() -> Any:
        # The tool's worker thread waits for the answer, so the wait has a limit.
        with anyio.fail_after(ANSWER_TIMEOUT_SECONDS):
            return await ctx.elicit(message, response_type=Approval)

    try:
        # Sync tools run in an AnyIO worker thread; the elicitation runs on the loop.
        result = anyio.from_thread.run(ask)
    except TimeoutError:
        _audit(tool_name, "session", "timeout", approval_id)
        return _error(
            tool_name,
            ErrorCode.CONFIRMATION_FAILED,
            f"The user did not answer the approval request for {tool_name} in time. "
            "Nothing was changed.",
            "Ask the user whether to try again.",
        )
    except Exception as exc:  # noqa: BLE001 - any failure to ask must fail closed
        _audit(tool_name, "session", "failed", approval_id, exc_info=True)
        return _error(
            tool_name,
            ErrorCode.CONFIRMATION_FAILED,
            f"Could not get the user's approval for {tool_name} ({type(exc).__name__}). "
            "Nothing was changed.",
            "Ask the user whether to try again.",
        )
    finally:
        _waiting.release()
    action = getattr(result, "action", None)
    approved = action == "accept" and getattr(getattr(result, "data", None), APPROVE_FIELD, None)
    decision: Decision = (
        "accept" if approved is True else ("cancel" if action == "cancel" else "decline")
    )
    return _act_on(tool_name, "session", decision, arguments, run, approval_id)


def _act_on(
    tool_name: str,
    channel: Channel,
    decision: Decision,
    arguments: dict[str, Any],
    run: Callable[[dict[str, Any]], Any],
    approval_id: str,
) -> Any:
    _audit(tool_name, channel, decision, approval_id)
    if decision == "accept":
        return run(arguments)
    return _error(
        tool_name,
        ErrorCode.CONFIRMATION_DECLINED,
        f"The user did not approve {tool_name}. Nothing was changed.",
        "Tell the user the action did not run. Do not retry unless the user asks.",
    )


def _decision(answer: Any) -> Decision:
    """'accept' only for an accepted form that approves; otherwise 'decline' or 'cancel'."""
    action = getattr(answer, "action", None)
    if action == "accept":
        content = getattr(answer, "content", None) or {}
        return "accept" if content.get(APPROVE_FIELD) is True else "decline"
    return "cancel" if action == "cancel" else "decline"


def _elicit_request(message: str) -> mcp_types.ElicitRequest:
    return mcp_types.ElicitRequest(
        params=mcp_types.ElicitRequestFormParams(
            message=message, requested_schema=get_elicitation_schema(Approval)
        )
    )


def _read_state(state: Any) -> dict[str, Any]:
    """The state this module minted, or ``{}`` if it is not ours or not this version."""
    try:
        minted = json.loads(state)
    except (TypeError, ValueError):
        return {}
    if not isinstance(minted, dict) or minted.get("v") != _STATE_VERSION:
        return {}
    return minted


def _new_approval_id() -> str:
    return secrets.token_urlsafe(12)


def _sentences_for_people(text: Any) -> str:
    """The preview's own sentences as one paragraph, without the ones for the agent."""
    if not isinstance(text, str) or not text.strip():
        return ""
    return _visible(
        " ".join(
            sentence
            for sentence in _SENTENCE_END.split(" ".join(text.split()))
            if "confirmed=" not in sentence.lower()
        )
    )


def _warnings(details: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for key, value in details.items():
        if not _WARNING_KEY.search(key) or not value:
            continue
        values = value if isinstance(value, list | tuple) else [value]
        found.extend(str(item) for item in values if item)
    return found


def _render_details(details: dict[str, Any]) -> str:
    """One ``key: value`` line per field, in a stable order; empty fields are left out."""
    lines: list[str] = []
    for key in sorted(details):
        value = details[key]
        if value is None:
            continue
        if isinstance(value, str) and len(value.splitlines()) > 1:
            # Multi-line text (a script, pipeline code) goes on its own indented lines.
            lines.append(f"{key}:")
            lines.extend(f"  {_visible(line)}" for line in value.splitlines())
        else:
            lines.append(f"{key}: {_render_value(value)}")
    rendered = "\n".join(lines)
    if len(rendered) > _MAX_DETAILS_CHARS:
        rendered = rendered[:_MAX_DETAILS_CHARS].rstrip() + "\n... (truncated)"
    return rendered


def _render_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _inline(value)
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list | tuple) and all(
        isinstance(item, str | int | float) and not isinstance(item, bool) for item in value
    ):
        return ", ".join(_inline(str(item)) for item in value) if value else "(none)"
    # JSON escapes line breaks, control characters and non-ASCII text itself.
    return json.dumps(value, sort_keys=True, default=str, separators=(", ", ": "))


def _inline(text: str) -> str:
    """``text`` on one line, with its hidden characters shown escaped."""
    return _visible(" ".join(text.splitlines()))


def _visible(text: str) -> str:
    """Escape control and format characters (terminal escapes, bidi overrides)."""
    return "".join(
        char
        if char in "\n\t" or unicodedata.category(char) not in ("Cc", "Cf")
        else f"\\u{ord(char):04x}"
        for char in text
    )


def _current_context() -> Any:
    from fastmcp.server.dependencies import get_context

    try:
        return get_context()
    except RuntimeError:  # called outside an MCP request, e.g. from a unit test
        return None


def _is_error(result: Any) -> bool:
    return isinstance(result, dict) and ("error" in result or "error_code" in result)


def _error(tool_name: str, code: str, message: str, hint: str) -> dict[str, Any]:
    payload = ToolError(error=message, error_code=code, hint=hint).model_dump()
    payload["tool"] = tool_name
    return payload


def _audit(
    tool_name: str,
    channel: Channel | None,
    outcome: Outcome,
    approval_id: str | None = None,
    *,
    exc_info: bool = False,
) -> None:
    """Log the confirmation step and mark it on the tool's span (``_audit_wrap``).

    On 2026-07-28 the question and the answer arrive in separate requests, each
    with its own correlation id; ``id`` ties the two audit lines together.
    ``exc_info`` adds the traceback of the exception being handled to the log line;
    the agent never sees it.
    """
    confirmation: dict[str, Any] = {"channel": channel, "outcome": outcome}
    if approval_id is not None:
        confirmation["id"] = approval_id
    logger.log(
        logging.WARNING if outcome in _WARNING_OUTCOMES else logging.INFO,
        "tool_confirmation",
        extra={"audit": True, "tool": tool_name, "confirmation": confirmation},
        exc_info=exc_info,
    )
    if _trace is not None:
        span = _trace.get_current_span()
        span.set_attribute("kubeflow.confirmation.outcome", outcome)
        if channel is not None:
            span.set_attribute("kubeflow.confirmation.channel", channel)
        if approval_id is not None:
            span.set_attribute("kubeflow.confirmation.id", approval_id)
