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

"""Tests for long-running tool dispatch: thread budget, cancellation and progress."""

import inspect
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from anyio import to_thread
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from kubeflow_mcp.core import long_running
from kubeflow_mcp.core.long_running import (
    ToolCancelled,
    blocking_tool_names,
    cancellable_sleep,
    get_blocking_limiter,
    offload,
    raise_if_cancelled,
    report_progress,
)
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.resilience import CircuitState, get_breaker
from kubeflow_mcp.core.server import _audit_wrap, create_server
from kubeflow_mcp.optimizer import CLIENT_TOOL_ANNOTATIONS as OPTIMIZER_ANNOTATIONS
from kubeflow_mcp.trainer import CLIENT_TOOL_ANNOTATIONS as TRAINER_ANNOTATIONS
from kubeflow_mcp.trainer.api import monitoring


async def _until(predicate: Callable[[], bool]) -> None:
    while not predicate():
        await anyio.sleep(0.005)


def _always(_kwargs: dict[str, Any]) -> bool:
    return True


def _never(_kwargs: dict[str, Any]) -> bool:
    return False


# ─── Helpers outside a dispatched call ─────────────────────────────────────


def test_helpers_do_nothing_outside_a_dispatched_call() -> None:
    raise_if_cancelled()
    report_progress("idle", total=1)


def test_cancellable_sleep_is_a_plain_sleep_outside_a_dispatched_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr(long_running.time, "sleep", slept.append)
    cancellable_sleep(3)
    assert slept == [3]


def test_cancellable_sleep_sleeps_the_full_interval_when_not_cancelled(
    tool_call: threading.Event,
) -> None:
    start = time.monotonic()
    cancellable_sleep(0.05)
    assert time.monotonic() - start >= 0.05


def test_cancellable_sleep_ends_when_the_request_is_cancelled(tool_call: threading.Event) -> None:
    cancel = threading.Timer(0.05, tool_call.set)
    cancel.start()
    start = time.monotonic()
    try:
        with pytest.raises(ToolCancelled):
            cancellable_sleep(30)
    finally:
        cancel.cancel()
    assert time.monotonic() - start < 5


def test_blocking_tool_names_reads_the_blocking_tag() -> None:
    annotations = {
        "wait": {"tags": ["monitoring", "blocking"]},
        "get": {"tags": ["monitoring"]},
        "bare": {},
    }
    assert blocking_tool_names(annotations) == {"wait"}


def test_only_the_wait_tools_are_blocking() -> None:
    annotations = {**TRAINER_ANNOTATIONS, **OPTIMIZER_ANNOTATIONS}
    assert blocking_tool_names(annotations) == {"wait_for_training", "wait_for_hpo_experiment"}


def test_blocking_limiter_is_per_event_loop() -> None:
    first = anyio.run(_get_limiter)
    second = anyio.run(_get_limiter)
    assert first is not second
    assert first.total_tokens == long_running.MAX_CONCURRENT_BLOCKING_CALLS


async def _get_limiter() -> anyio.CapacityLimiter:
    limiter = get_blocking_limiter()
    assert get_blocking_limiter() is limiter
    return limiter


# ─── offload ───────────────────────────────────────────────────────────────


async def test_offload_keeps_the_signature_and_returns_the_result() -> None:
    def tool(name: str, limit: int = 5) -> dict[str, Any]:
        return {"name": name, "limit": limit}

    wrapped = offload(tool, is_blocking=_never)

    assert inspect.iscoroutinefunction(wrapped)
    assert inspect.signature(wrapped) == inspect.signature(tool)
    assert await wrapped(name="job-1") == {"name": "job-1", "limit": 5}


async def test_offload_reraises_tool_errors() -> None:
    def tool() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await offload(tool, is_blocking=_always)()


async def test_tool_sees_the_callers_context() -> None:
    request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
    request_id.set("req-1")

    def tool() -> str | None:
        return request_id.get()

    assert await offload(tool, is_blocking=_always)() == "req-1"


@pytest.mark.parametrize("blocking", [True, False])
async def test_offload_runs_each_call_on_the_limiter_it_picks(blocking: bool) -> None:
    entered = threading.Event()
    release = threading.Event()

    def tool() -> None:
        entered.set()
        release.wait(5)

    default_limiter = to_thread.current_default_thread_limiter()
    async with anyio.create_task_group() as tg:
        try:
            tg.start_soon(offload(tool, is_blocking=lambda _kwargs: blocking))
            with anyio.fail_after(5):
                await _until(entered.is_set)
            assert get_blocking_limiter().borrowed_tokens == (1 if blocking else 0)
            assert default_limiter.borrowed_tokens == (0 if blocking else 1)
        finally:
            release.set()


async def test_blocking_calls_past_the_limit_wait_for_a_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(long_running, "MAX_CONCURRENT_BLOCKING_CALLS", 2)
    lock = threading.Lock()
    running = [0]
    release = threading.Event()

    def tool() -> None:
        with lock:
            running[0] += 1
        release.wait(5)

    async with anyio.create_task_group() as tg:
        try:
            for _ in range(3):
                tg.start_soon(offload(tool, is_blocking=_always))
            # A call holds its slot before its thread enters the tool, so wait for both.
            with anyio.fail_after(5):
                await _until(
                    lambda: (
                        running[0] == 2 and get_blocking_limiter().statistics().tasks_waiting == 1
                    )
                )
            # The third call stays queued while the first two hold the slots.
            await anyio.sleep(0.05)
            assert running[0] == 2
        finally:
            release.set()
    assert running[0] == 3


async def test_a_call_cancelled_while_waiting_for_a_slot_never_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(long_running, "MAX_CONCURRENT_BLOCKING_CALLS", 1)
    started: list[str] = []
    release = threading.Event()

    def tool(name: str) -> None:
        started.append(name)
        release.wait(5)

    wrapper = offload(tool, is_blocking=_always)
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            try:
                tg.start_soon(lambda: wrapper(name="running"))
                await _until(lambda: started == ["running"])
                async with anyio.create_task_group() as queued:
                    queued.start_soon(lambda: wrapper(name="queued"))
                    await _until(lambda: get_blocking_limiter().statistics().tasks_waiting == 1)
                    queued.cancel_scope.cancel()
                # The cancelled call gave up its place without waiting for a slot.
                assert get_blocking_limiter().statistics().tasks_waiting == 0
            finally:
                release.set()
    assert started == ["running"]


async def test_cancelling_the_call_stops_the_tool_and_frees_its_slot() -> None:
    polls = [0]
    seen: list[str] = []

    def poll_until_cancelled() -> None:
        try:
            while True:
                polls[0] += 1
                time.sleep(0.01)
                raise_if_cancelled()
        except ToolCancelled:
            seen.append("cancelled")
            raise

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(offload(poll_until_cancelled, is_blocking=_always))
            await _until(lambda: polls[0] >= 3)
            tg.cancel_scope.cancel()

    # The wrapper returns only once the worker thread has, so its slot is free and
    # nothing polls any more.
    assert seen == ["cancelled"]
    assert get_blocking_limiter().borrowed_tokens == 0
    polls_after_cancel = polls[0]
    await anyio.sleep(0.05)
    assert polls[0] == polls_after_cancel


async def test_report_progress_sends_elapsed_time_and_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[float, float | None, str | None]] = []

    async def send(progress: float, total: float | None, message: str | None) -> None:
        sent.append((progress, total, message))

    monkeypatch.setattr(long_running, "_progress_sender", lambda: send)

    def tool() -> str:
        report_progress("Created", total=10)
        time.sleep(0.01)
        report_progress("Running", total=10)
        return "done"

    assert await offload(tool, is_blocking=_always)() == "done"
    assert [(total, message) for _, total, message in sent] == [(10, "Created"), (10, "Running")]
    assert 0 <= sent[0][0] < sent[1][0]


async def test_a_cancel_during_a_progress_send_ends_the_call_as_cancelled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sending = threading.Event()
    seen: list[type[BaseException]] = []

    async def slow_send(progress: float, total: float | None, message: str | None) -> None:
        sending.set()
        await anyio.sleep(5)

    monkeypatch.setattr(long_running, "_progress_sender", lambda: slow_send)
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")

    def wait_for_job() -> None:
        try:
            report_progress("Running")
        except BaseException as exc:
            seen.append(type(exc))
            raise

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(offload(_audit_wrap(wait_for_job), is_blocking=_always))
            await _until(sending.is_set)
            tg.cancel_scope.cancel()

    # The event loop's CancelledError would skip the cancelled path in _audit_wrap,
    # which releases the breaker slot and audits the call as cancelled.
    assert seen == [ToolCancelled]
    cancelled = [r for r in caplog.records if getattr(r, "cancelled", False)]
    assert [r.tool for r in cancelled] == ["wait_for_job"]


async def test_progress_errors_do_not_fail_the_tool(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts: list[str | None] = []

    async def broken(progress: float, total: float | None, message: str | None) -> None:
        attempts.append(message)
        raise RuntimeError("stream closed")

    monkeypatch.setattr(long_running, "_progress_sender", lambda: broken)
    caplog.set_level(logging.WARNING, logger=long_running.__name__)

    def tool() -> str:
        report_progress("Created")
        report_progress("Running")
        return "done"

    assert await offload(tool, is_blocking=_always)() == "done"
    # One warning, then no more sends on a stream that is already broken.
    assert attempts == ["Created"]
    warnings = [r for r in caplog.records if r.name == long_running.__name__]
    assert [r.levelno for r in warnings] == [logging.WARNING]


# ─── Through the MCP server ────────────────────────────────────────────────


class _FakeTrainer:
    """Stands in for TrainerClient.wait_for_job_status, which calls the callbacks once
    per poll and then sleeps for the polling interval.

    With ``hold`` set, every call blocks until it is released instead of polling. Like
    the SDK, a wait gives up with ``TimeoutError`` after a bounded number of polls, so
    a regression makes these tests fail rather than hang.
    """

    max_polls = 300

    def __init__(self, *, polls_until_complete: int | None = None, hold: bool = False) -> None:
        self.polls_until_complete = polls_until_complete
        self.hold = hold
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.entered = 0
        self.polls = 0
        self.cancelled = 0

    def wait_for_job_status(
        self,
        *,
        name: str,
        status: set[str],
        timeout: int,
        polling_interval: int,
        callbacks: list[Callable[[Any], None]],
    ) -> SimpleNamespace:
        with self.lock:
            self.entered += 1
        if self.hold:
            self.release.wait(10)
            return SimpleNamespace(name=name, status="Complete")
        job = SimpleNamespace(name=name, status="Running", steps=[], num_nodes=1)
        try:
            while True:
                with self.lock:
                    self.polls += 1
                for callback in callbacks:
                    callback(job)
                if self.polls == self.polls_until_complete:
                    return SimpleNamespace(name=name, status="Complete")
                if self.polls >= self.max_polls:
                    raise TimeoutError(f"Timeout waiting for TrainJob {name}")
                time.sleep(0.01)
        except ToolCancelled:
            with self.lock:
                self.cancelled += 1
            raise


@pytest.fixture
def trainer(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[_FakeTrainer], _FakeTrainer]]:
    def use(fake: _FakeTrainer) -> _FakeTrainer:
        monkeypatch.setattr(monitoring, "get_trainer_client_for_namespace", lambda _ns=None: fake)
        monkeypatch.setattr(monitoring, "check_namespace_allowed", lambda _ns: None)
        return fake

    previous = get_effective_persona()
    yield use
    set_effective_persona(previous)


async def _call(
    client: Client, mode: str, tool: str, arguments: dict[str, Any], **kwargs: Any
) -> CallToolResult:
    if mode == "full":
        return await client.call_tool(tool, arguments, raise_on_error=False, **kwargs)
    return await client.call_tool(
        "execute_tool",
        {"tool_name": tool, "arguments": arguments},
        raise_on_error=False,
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["full", "progressive"])
async def test_waits_do_not_starve_other_tool_calls(
    trainer: Callable[[_FakeTrainer], _FakeTrainer], mode: str
) -> None:
    # As many waits as anyio's default thread limiter, which every sync tool call
    # shares. Before waits had their own limiter, the next call could not start.
    waits = to_thread.current_default_thread_limiter().total_tokens
    fake = trainer(_FakeTrainer(hold=True))

    async with Client(create_server(persona="platform-admin", mode=mode)) as client:
        async with anyio.create_task_group() as tg:
            try:
                for _ in range(waits):
                    tg.start_soon(_call, client, mode, "wait_for_training", {"name": "job-1"})
                with anyio.fail_after(10):
                    await _until(lambda: fake.entered == waits)
                with anyio.fail_after(5):
                    result = await _call(client, mode, "get_server_logs", {"limit": 1})
                assert not result.is_error
            finally:
                fake.release.set()


@pytest.mark.parametrize("mode", ["full", "progressive"])
async def test_cancelling_a_wait_stops_polling_and_spares_the_breaker(
    trainer: Callable[[_FakeTrainer], _FakeTrainer], mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    fake = trainer(_FakeTrainer())
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")

    async with Client(create_server(persona="platform-admin", mode=mode)) as client:
        with anyio.fail_after(10):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_call, client, mode, "wait_for_training", {"name": "job-1"})
                await _until(lambda: fake.polls >= 3)
                tg.cancel_scope.cancel()
            await _until(lambda: fake.cancelled == 1)
        polls_after_cancel = fake.polls
        await anyio.sleep(0.05)
        assert fake.polls == polls_after_cancel

    breaker = get_breaker("wait_for_training")
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0
    audited = "wait_for_training" if mode == "full" else "execute_tool"
    cancelled = [r for r in caplog.records if getattr(r, "cancelled", False)]
    assert [(r.tool, r.success) for r in cancelled] == [(audited, False)]


@pytest.mark.parametrize("mode", ["full", "progressive"])
async def test_wait_for_training_reports_progress(
    trainer: Callable[[_FakeTrainer], _FakeTrainer], mode: str
) -> None:
    trainer(_FakeTrainer(polls_until_complete=3))
    received: list[tuple[float, float | None, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        received.append((progress, total, message))

    async with Client(create_server(persona="platform-admin", mode=mode)) as client:
        result = await _call(
            client,
            mode,
            "wait_for_training",
            {"name": "job-1", "timeout_seconds": 60},
            progress_handler=on_progress,
        )

    assert result.structured_content["data"]["reached"] is True
    assert [(total, message) for _, total, message in received] == [
        (60, "TrainJob 'job-1' is Running")
    ] * 3
    progress = [value for value, _, _ in received]
    assert progress == sorted(set(progress))
