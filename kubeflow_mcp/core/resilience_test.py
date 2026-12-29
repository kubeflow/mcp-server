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

"""Tests for core/resilience.py — circuit breaker, rate limiter, retry."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from unittest.mock import AsyncMock

import pytest

from kubeflow_mcp.core.resilience import (
    CircuitBreaker,
    CircuitState,
    RateLimiter,
    SessionManager,
    configure_circuit_breaker,
    get_breaker,
    reset_breakers,
    retry_with_backoff,
    retry_with_backoff_async,
    with_circuit_breaker,
)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Hand-driven monotonic clock for the resilience module.

    A real sleep is measured through time.monotonic(), whose resolution is
    15.625 ms on Windows. That is coarser than the margins these tests allow,
    so a sleep can read shorter than it was. Advancing a fake clock removes the
    dependence on how finely the platform measures time.
    """
    now = [1000.0]
    monkeypatch.setattr("kubeflow_mcp.core.resilience.time.monotonic", lambda: now[0])

    def advance(seconds: float) -> None:
        now[0] += seconds

    return advance


# ─── CircuitBreaker ─────────────────────────────────────────────────────────


class TestCircuitBreaker:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"failure_threshold": 0}, "failure_threshold"),
            ({"failure_threshold": -1}, "failure_threshold"),
            ({"recovery_timeout": -0.1}, "recovery_timeout"),
            ({"half_open_max_calls": 0}, "half_open_max_calls"),
            ({"half_open_max_calls": -1}, "half_open_max_calls"),
        ],
    )
    def test_rejects_invalid_configuration(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            CircuitBreaker(**kwargs)

    def test_zero_recovery_timeout_is_allowed(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0)
        cb.record_failure()
        assert cb.acquire() is not None
        assert cb.state == CircuitState.HALF_OPEN

    def test_starts_closed(self):
        cb = CircuitBreaker()
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True

    def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.can_execute() is False

    def test_stays_closed_below_threshold(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(4):
            cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        assert cb.can_execute() is True

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb.failure_count == 0

    @pytest.mark.slow
    def test_transitions_to_half_open(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

        time.sleep(0.02)
        assert cb.can_execute() is True
        assert cb.state == CircuitState.HALF_OPEN

    @pytest.mark.slow
    def test_half_open_to_closed_on_successes(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01, half_open_max_calls=2)
        cb.record_failure()
        time.sleep(0.02)
        cb.can_execute()  # triggers HALF_OPEN
        cb.record_success()
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.slow
    def test_half_open_to_open_on_failure(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        cb.can_execute()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

    def test_half_open_max_calls_limit(self, clock):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05, half_open_max_calls=2)
        cb.record_failure()
        clock(0.06)

        assert cb.can_execute() is True
        assert cb.can_execute() is True
        assert cb.can_execute() is False
        assert cb.half_open_calls == 2

    @pytest.mark.slow
    def test_full_window_is_not_replaced_while_probes_are_out(self):
        """A slow probe keeps its window, however long it takes to report."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01, half_open_max_calls=1)
        cb.record_failure()
        time.sleep(0.02)

        assert cb.can_execute() is True
        time.sleep(0.02)
        assert cb.can_execute() is False

    def test_release_hands_back_a_half_open_slot(self):
        """A call that says nothing about the backend frees its slot without counting."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0, half_open_max_calls=2)
        cb.record_failure()

        first = cb.acquire()
        cb.acquire()
        assert cb.acquire() is None

        cb.release(first)
        assert cb.half_open_calls == 1
        assert cb.acquire() is not None
        assert cb.state == CircuitState.HALF_OPEN

    def test_release_does_not_reset_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.release(cb.acquire())
        assert cb.failure_count == 2

    def test_late_report_from_previous_window_is_ignored(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0, half_open_max_calls=3)
        cb.record_failure()

        slow = cb.acquire()
        cb.record_failure(cb.acquire())  # sends that window back to OPEN
        current = cb.acquire()  # and this opens the next one

        cb.record_success(slow)
        cb.release(slow)
        cb.record_failure(slow)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.half_open_calls == 1

        # Two fresh successes are one short of closing, so the late one did not count.
        cb.record_success(current)
        cb.record_success(current)
        assert cb.state == CircuitState.HALF_OPEN

    def test_recovery_ignores_wall_clock_jumps(self, monkeypatch):
        """A wall-clock jump must not release the circuit before its timeout."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=60.0)
        cb.record_failure()

        jumped = time.time() + 3600
        monkeypatch.setattr("time.time", lambda: jumped)
        assert cb.can_execute() is False
        assert cb.state == CircuitState.OPEN

    def test_concurrent_record_failure_is_atomic(self):
        """Concurrent record_failure calls must not lose increments."""
        cb = CircuitBreaker(failure_threshold=10_000, recovery_timeout=60.0)
        num_threads = 8
        ops_per_thread = 100
        barrier = threading.Barrier(num_threads)

        def worker():
            barrier.wait()
            for _ in range(ops_per_thread):
                cb.record_failure()

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert cb.failure_count == num_threads * ops_per_thread
        assert cb.state == CircuitState.CLOSED

    def test_concurrent_half_open_successes_close_circuit(self):
        """Concurrent record_success calls for all probes must close the circuit cleanly."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0, half_open_max_calls=5)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

        generations = [cb.acquire() for _ in range(cb.half_open_max_calls)]
        assert all(g == 1 for g in generations)
        assert cb.state == CircuitState.HALF_OPEN

        barrier = threading.Barrier(cb.half_open_max_calls)

        def worker(gen: int | None):
            barrier.wait()
            cb.record_success(gen)

        threads = [threading.Thread(target=worker, args=(g,)) for g in generations]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert cb.state == CircuitState.CLOSED
        assert cb.failure_count == 0

    def test_concurrent_half_open_limits_probes_to_max_calls(self):
        """Only half_open_max_calls threads may acquire probes in a half-open window."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0, half_open_max_calls=3)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

        num_threads = 10
        barrier = threading.Barrier(num_threads)
        generations: list[int | None] = []
        results_lock = threading.Lock()

        def worker():
            barrier.wait()
            gen = cb.acquire()
            with results_lock:
                generations.append(gen)

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        granted = [g for g in generations if g is not None]
        assert len(granted) == cb.half_open_max_calls
        assert set(granted) == {1}
        assert cb.state == CircuitState.HALF_OPEN


# ─── get_breaker / configure ────────────────────────────────────────────────


class TestGetBreaker:
    @pytest.mark.parametrize(
        ("failure_threshold", "recovery_timeout", "message"),
        [
            (0, 30.0, "failure_threshold"),
            (-1, 30.0, "failure_threshold"),
            (5, -0.1, "recovery_timeout"),
        ],
    )
    def test_configure_rejects_invalid_values(self, failure_threshold, recovery_timeout, message):
        with pytest.raises(ValueError, match=message):
            configure_circuit_breaker(
                failure_threshold=failure_threshold,
                recovery_timeout=recovery_timeout,
            )

    def test_returns_same_instance(self):
        a = get_breaker("tool_a")
        b = get_breaker("tool_a")
        assert a is b

    def test_different_names_different_instances(self):
        a = get_breaker("tool_x")
        b = get_breaker("tool_y")
        assert a is not b

    def test_configure_affects_new_breakers(self):
        configure_circuit_breaker(failure_threshold=99, recovery_timeout=999.0)
        cb = get_breaker("configured_tool")
        assert cb.failure_threshold == 99
        assert cb.recovery_timeout == 999.0
        configure_circuit_breaker(failure_threshold=5, recovery_timeout=30.0)


class TestResetBreakers:
    def test_clears_all(self):
        original = get_breaker("should_disappear")
        for _ in range(3):
            original.record_failure()
        assert original.failure_count >= 3

        reset_breakers()
        new = get_breaker("should_disappear")
        assert new is not original
        assert new.failure_count == 0


# ─── with_circuit_breaker decorator ─────────────────────────────────────────


class TestWithCircuitBreaker:
    def test_success_path(self):
        @with_circuit_breaker()
        def ok():
            return 42

        assert ok() == 42

    def test_failure_raises_and_records(self):
        breaker = CircuitBreaker(failure_threshold=5)

        @with_circuit_breaker(breaker=breaker)
        def fail():
            raise ValueError("boom")

        with pytest.raises(ValueError):
            fail()

        assert breaker.failure_count == 1

    def test_open_breaker_raises_runtime_error(self):
        breaker = CircuitBreaker(failure_threshold=1)
        breaker.record_failure()

        @with_circuit_breaker(breaker=breaker)
        def blocked():
            return "should not run"

        with pytest.raises(RuntimeError, match="Circuit breaker open"):
            blocked()


# ─── RateLimiter ─────────────────────────────────────────────────────────────


class TestRateLimiter:
    def test_acquire_succeeds_with_capacity(self):
        rl = RateLimiter(rate=100.0, capacity=10.0)
        assert rl.acquire() is True

    @pytest.mark.parametrize(
        ("rate", "capacity"),
        [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)],
    )
    def test_rejects_non_positive_configuration(self, rate, capacity):
        with pytest.raises(ValueError):
            RateLimiter(rate=rate, capacity=capacity)

    def test_acquire_fails_when_exhausted(self):
        rl = RateLimiter(rate=1.0, capacity=1.0)
        rl.acquire()
        assert rl.acquire() is False

    @pytest.mark.parametrize("tokens", [0.0, -1.0])
    def test_acquire_rejects_non_positive_tokens(self, tokens):
        rl = RateLimiter(rate=10.0, capacity=5.0)

        with pytest.raises(ValueError, match="tokens must be greater than zero"):
            rl.acquire(tokens)

        assert rl.acquire(5.0) is True

    def test_tokens_refill_over_time(self, clock):
        rl = RateLimiter(rate=1000.0, capacity=5.0)
        for _ in range(5):
            rl.acquire()
        assert rl.acquire() is False
        clock(0.01)
        assert rl.acquire() is True

    def test_acquire_ignores_wall_clock_jumps(self, monkeypatch):
        """A backward wall-clock step must not drain the bucket.

        time.time is patched because that is the clock the limiter used to read.
        Patching monotonic would assert a step it cannot make.
        """
        rl = RateLimiter(rate=10.0, capacity=5.0)

        monkeypatch.setattr("time.time", lambda: 0.0)
        assert rl.acquire() is True

    def test_concurrent_acquire_respects_capacity(self, monkeypatch):
        """Concurrent acquire calls must never grant more tokens than capacity."""
        monkeypatch.setattr("time.monotonic", lambda: 100.0)
        capacity = 25
        rl = RateLimiter(rate=10.0, capacity=float(capacity))
        num_threads = 10
        attempts_per_thread = 5
        barrier = threading.Barrier(num_threads)
        results: list[bool] = []
        results_lock = threading.Lock()

        def worker():
            local_results: list[bool] = []
            barrier.wait()
            for _ in range(attempts_per_thread):
                local_results.append(rl.acquire())
            with results_lock:
                results.extend(local_results)

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == num_threads * attempts_per_thread
        assert sum(results) == capacity


# ─── retry_with_backoff ─────────────────────────────────────────────────────


class TestRetryWithBackoff:
    def test_succeeds_on_first_try(self):
        @retry_with_backoff(max_retries=3, base_delay=0.001)
        def ok():
            return "done"

        assert ok() == "done"

    def test_retries_then_succeeds(self):
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.001)
        def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "ok"

        assert flaky() == "ok"
        assert call_count == 3

    def test_raises_after_all_retries_exhausted(self):
        @retry_with_backoff(max_retries=2, base_delay=0.001)
        def always_fail():
            raise ValueError("permanent")

        with pytest.raises(ValueError, match="permanent"):
            always_fail()

    def test_does_not_retry_non_retryable_exception(self):
        call_count = 0

        @retry_with_backoff(
            max_retries=3,
            base_delay=0.001,
            retryable_exceptions=(ConnectionError,),
        )
        def fail_fast():
            nonlocal call_count
            call_count += 1
            raise ValueError("non-retryable")

        with pytest.raises(ValueError, match="non-retryable"):
            fail_fast()

        assert call_count == 1

    def test_retries_matching_retryable_exception(self):
        call_count = 0

        @retry_with_backoff(
            max_retries=3,
            base_delay=0.001,
            retryable_exceptions=(ConnectionError,),
        )
        def flaky_connection():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("transient")
            return "ok"

        assert flaky_connection() == "ok"
        assert call_count == 3


# ─── retry_with_backoff_async ─────────────────────────────────────────────


class TestRetryWithBackoffAsync:
    """Tests for retry_with_backoff_async — cap, jitter, and retry logic."""

    async def test_succeeds_on_first_try(self):
        async def ok():
            return "done"

        result = await retry_with_backoff_async(ok)
        assert result == "done"

    async def test_retries_then_succeeds(self, monkeypatch):
        monkeypatch.setattr("asyncio.sleep", AsyncMock())
        call_count = 0

        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "ok"

        result = await retry_with_backoff_async(flaky, max_retries=3, base_delay=1.0)
        assert result == "ok"
        assert call_count == 3

    async def test_raises_after_all_retries_exhausted(self, monkeypatch):
        monkeypatch.setattr("asyncio.sleep", AsyncMock())

        async def always_fail():
            raise ValueError("permanent")

        with pytest.raises(ValueError, match="permanent"):
            await retry_with_backoff_async(always_fail, max_retries=2, base_delay=1.0)

    async def test_delay_is_capped_at_max_delay(self, monkeypatch):
        """asyncio.sleep must never receive a value exceeding max_delay (jitter=0)."""
        sleep_calls: list[float] = []

        async def fake_sleep(secs: float) -> None:
            sleep_calls.append(secs)

        monkeypatch.setattr("asyncio.sleep", fake_sleep)
        monkeypatch.setattr("random.uniform", lambda a, b: 0.0)

        async def always_fail():
            raise ValueError("x")

        with pytest.raises(ValueError):
            await retry_with_backoff_async(
                always_fail,
                max_retries=10,
                base_delay=1.0,
                max_delay=30.0,
                jitter=0.0,
            )

        assert sleep_calls, "expected at least one sleep call"
        assert max(sleep_calls) <= 30.0, (
            f"delay exceeded max_delay=30.0; got max={max(sleep_calls)}"
        )

    async def test_jitter_is_applied(self, monkeypatch):
        """random.uniform must be called with bounds derived from the capped delay."""
        sleep_calls: list[float] = []
        uniform_calls: list[tuple[float, float]] = []

        async def fake_sleep(secs: float) -> None:
            sleep_calls.append(secs)

        def fake_uniform(a: float, b: float) -> float:
            uniform_calls.append((a, b))
            return b

        monkeypatch.setattr("asyncio.sleep", fake_sleep)
        monkeypatch.setattr("random.uniform", fake_uniform)

        async def always_fail():
            raise ValueError("x")

        with pytest.raises(ValueError):
            await retry_with_backoff_async(
                always_fail,
                max_retries=2,
                base_delay=1.0,
                max_delay=30.0,
                jitter=0.1,
            )

        assert uniform_calls, "expected random.uniform to be called"
        # For attempt 0: capped delay = min(1.0 * 2^0, 30) = 1.0; jitter bounds = (-0.1, 0.1)
        lo, hi = uniform_calls[0]
        assert lo < 0 and hi > 0, "jitter bounds should straddle zero"
        assert abs(lo) == pytest.approx(abs(hi)), "jitter bounds should be symmetric"
        assert sleep_calls == [1.1, 2.2]

    async def test_no_sleep_after_last_attempt(self, monkeypatch):
        """Sleep must not be called after the final failed attempt."""
        sleep_calls: list[float] = []

        async def fake_sleep(secs: float) -> None:
            sleep_calls.append(secs)

        monkeypatch.setattr("asyncio.sleep", fake_sleep)

        async def always_fail():
            raise ValueError("x")

        with pytest.raises(ValueError):
            await retry_with_backoff_async(always_fail, max_retries=2, base_delay=0.001)

        # max_retries=2 → 3 total attempts → sleep called exactly 2 times (not after the last).
        assert len(sleep_calls) == 2

    async def test_passes_args_and_kwargs(self):
        """Positional and keyword arguments must be forwarded to the wrapped function."""

        async def add(a: int, b: int = 0) -> int:
            return a + b

        result = await retry_with_backoff_async(add, 3, b=4)
        assert result == 7


# ─── SessionManager ─────────────────────────────────────────────────────────


class TestSessionManager:
    def test_not_stale_after_activity(self):
        sm = SessionManager(max_age=60.0)
        sm.record_activity()
        assert sm.is_stale() is False

    @pytest.mark.slow
    def test_stale_after_max_age(self):
        sm = SessionManager(max_age=0.01)
        sm.record_activity()
        time.sleep(0.02)
        assert sm.is_stale() is True

    def test_not_stale_when_empty(self):
        sm = SessionManager()
        assert sm.is_stale() is False
