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

"""Dispatch for tools that block for minutes: own thread budget, cancellation, progress.

FastMCP runs a sync tool on anyio's default thread limiter (40 threads), which every
tool call on the server shares. A wait tool holds one of those threads until the job
finishes or the wait times out (up to an hour), so a few dozen concurrent waits stall
every other tool call. The thread also cannot be interrupted: when the client cancels
the request, the wait keeps polling the Kubernetes API until its own timeout.

:func:`offload` runs such a tool on a separate limiter and, when the MCP request is
cancelled, sets a flag that the tool checks between polls (:func:`raise_if_cancelled`,
or :func:`cancellable_sleep` to also end the sleep between polls).
While running, the tool can send MCP progress notifications (:func:`report_progress`).
Tools stay plain sync functions: called directly, outside an MCP request, both helpers
do nothing and the tool behaves exactly as before.
"""

import functools
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import anyio
from anyio import from_thread, to_thread
from anyio.lowlevel import RunVar

logger = logging.getLogger(__name__)

# Tag in CLIENT_TOOL_ANNOTATIONS that marks a tool as long-running.
BLOCKING_TOOL_TAG = "blocking"

# Blocking tools that may run at once. Calls past this wait for a slot instead of
# taking threads from the default limiter that short tool calls use.
MAX_CONCURRENT_BLOCKING_CALLS = 64

ProgressSender = Callable[[float, float | None, str | None], Awaitable[None]]


class ToolCancelled(BaseException):
    """Raised inside a tool when the MCP request that started it was cancelled.

    A ``BaseException``, like ``asyncio.CancelledError``, so the ``except Exception``
    blocks that turn tool failures into ``ToolError`` responses let it through.
    """


@dataclass(frozen=True)
class _CallState:
    cancelled: threading.Event
    started: float
    send_progress: ProgressSender | None
    # The event loop's cancellation exception. A worker thread cannot ask anyio for it.
    cancelled_exc_class: type[BaseException]
    progress_failed: threading.Event = field(default_factory=threading.Event)


_call_state: ContextVar[_CallState | None] = ContextVar("kubeflow_mcp_call_state", default=None)

# One limiter per event loop: an anyio limiter must not be shared across loops, and
# tests start a new loop per test.
_blocking_limiter: RunVar[anyio.CapacityLimiter] = RunVar("kubeflow_mcp_blocking_limiter")


def blocking_tool_names(annotations: dict[str, dict[str, Any]]) -> frozenset[str]:
    """Names of the tools whose annotations carry the ``blocking`` tag."""
    return frozenset(
        name for name, ann in annotations.items() if BLOCKING_TOOL_TAG in ann.get("tags", ())
    )


def get_blocking_limiter() -> anyio.CapacityLimiter:
    """Return the thread limiter for blocking tools in the running event loop."""
    try:
        return _blocking_limiter.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(MAX_CONCURRENT_BLOCKING_CALLS)
        _blocking_limiter.set(limiter)
        return limiter


def raise_if_cancelled() -> None:
    """Raise :class:`ToolCancelled` if the MCP request running this tool was cancelled.

    Call it between polls. Outside a dispatched call it does nothing.
    """
    state = _call_state.get()
    if state is not None and state.cancelled.is_set():
        raise ToolCancelled


def cancellable_sleep(seconds: float) -> None:
    """Sleep between polls, raising :class:`ToolCancelled` as soon as the request is cancelled.

    Outside a dispatched call this is :func:`time.sleep`.
    """
    state = _call_state.get()
    if state is None:
        time.sleep(seconds)
    elif state.cancelled.wait(seconds):
        raise ToolCancelled


def report_progress(message: str, total: float | None = None) -> None:
    """Send an MCP progress notification for the running tool call.

    The progress value is the seconds elapsed since the call started, so it only
    increases, as the MCP spec requires. Pass the call's timeout as ``total``. The
    notification is only sent when the client asked for progress (a ``progressToken``);
    outside a dispatched call this does nothing. Progress must never fail the tool: the
    first failure is logged and the call sends no more progress, so a broken stream
    does not log a warning on every poll.
    """
    state = _call_state.get()
    if (
        state is None
        or state.send_progress is None
        or state.cancelled.is_set()
        or state.progress_failed.is_set()
    ):
        return
    elapsed = time.monotonic() - state.started
    try:
        from_thread.run(state.send_progress, elapsed, total, message)
    except state.cancelled_exc_class as exc:
        # The send runs in the call's cancel scope, so a cancel that lands mid-send
        # surfaces here. End the call as cancelled, as raise_if_cancelled does.
        raise ToolCancelled from exc
    except Exception:
        state.progress_failed.set()
        logger.warning(
            "Could not send progress notification %r; no more progress will be sent for this call",
            message,
            exc_info=True,
        )


def _progress_sender() -> ProgressSender | None:
    """The current request's ``Context.report_progress``, or None outside a request."""
    from fastmcp.server.dependencies import get_context

    try:
        return get_context().report_progress
    except RuntimeError:
        return None


def offload(
    sync_fn: Callable[..., Any],
    *,
    is_blocking: Callable[[dict[str, Any]], bool],
) -> Callable[..., Awaitable[Any]]:
    """Wrap a sync tool so FastMCP awaits it on a worker thread chosen per call.

    Calls for which ``is_blocking(kwargs)`` is true run on the blocking limiter, the
    rest on anyio's default limiter (where FastMCP runs sync tools anyway). The wrapper
    keeps ``sync_fn``'s signature, so the tool's input and output schemas are unchanged.

    A call cancelled while it waits for a slot never runs. A call cancelled after its
    thread started has its cancelled flag set, and the wrapper waits for the thread to
    return before re-raising. A thread cannot be interrupted, and abandoning it would
    free its limiter slot while it still runs, so the limit would no longer bound the
    number of threads. A tool that checks :func:`raise_if_cancelled` between polls
    returns within one polling interval.
    """

    @functools.wraps(sync_fn)
    async def wrapper(**kwargs: Any) -> Any:
        state = _CallState(
            cancelled=threading.Event(),
            started=time.monotonic(),
            send_progress=_progress_sender(),
            cancelled_exc_class=anyio.get_cancelled_exc_class(),
        )
        limiter = get_blocking_limiter() if is_blocking(kwargs) else None
        outcome: dict[str, Any] = {}
        finished = anyio.Event()

        def run() -> Any:
            # to_thread runs this in a copy of the caller's context, so the state is
            # visible to the tool and to nothing else.
            _call_state.set(state)
            # The request may have been cancelled between taking a slot and the thread
            # starting. The tool must not start then: it may be a confirmed mutation
            # the client has given up on.
            raise_if_cancelled()
            return sync_fn(**kwargs)

        async def run_in_worker() -> None:
            # Waiting for a slot stays cancellable. Once the thread has started,
            # run_sync ignores cancellation and keeps the slot until the thread returns.
            try:
                outcome["result"] = await to_thread.run_sync(run, limiter=limiter)
            except anyio.get_cancelled_exc_class():
                raise
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                finished.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(run_in_worker)
            try:
                await finished.wait()
            except anyio.get_cancelled_exc_class():
                state.cancelled.set()
                raise

        if "error" in outcome:
            raise outcome["error"]
        return outcome["result"]

    return wrapper
