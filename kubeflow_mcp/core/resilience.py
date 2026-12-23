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

"""Resilience patterns: circuit breaker, retry, rate limiting."""

import asyncio
import logging
import random
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Thread-safe circuit breaker for Kubernetes API calls."""

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_max_calls: int = 3

    state: CircuitState = field(default=CircuitState.CLOSED)
    failure_count: int = field(default=0)
    last_failure_time: float = field(default=0.0)
    half_open_calls: int = field(default=0)
    _half_open_successes: int = field(default=0)
    _generation: int = field(default=0)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.failure_threshold <= 0:
            raise ValueError("failure_threshold must be greater than zero")
        if self.recovery_timeout < 0:
            raise ValueError("recovery_timeout must be non-negative")
        if self.half_open_max_calls <= 0:
            raise ValueError("half_open_max_calls must be greater than zero")
        self._lock = threading.Lock()

    def acquire(self) -> int | None:
        """Reserve a call and return its probe generation, or None if it is refused.

        The generation moves on each time a half-open window opens. Passing it back
        when recording lets a late report from an older window be ignored.
        """
        with self._lock:
            if self.state == CircuitState.CLOSED:
                return self._generation

            if self.state == CircuitState.OPEN:
                if time.monotonic() - self.last_failure_time >= self.recovery_timeout:
                    self.state = CircuitState.HALF_OPEN
                    self.half_open_calls = 0
                    self._half_open_successes = 0
                    self._generation += 1
                    logger.info("Circuit breaker: OPEN -> HALF_OPEN")
                    self.half_open_calls += 1
                    return self._generation
                return None

            if self.half_open_calls < self.half_open_max_calls:
                self.half_open_calls += 1
                return self._generation
            return None

    def can_execute(self) -> bool:
        """Check if call is allowed and atomically reserve a slot if half-open."""
        return self.acquire() is not None

    def _is_stale(self, generation: int | None) -> bool:
        """Whether a report belongs to an older probe window. Caller holds the lock."""
        return generation is not None and generation != self._generation

    def record_success(self, generation: int | None = None) -> None:
        """Record successful call."""
        with self._lock:
            if self._is_stale(generation):
                return
            if self.state == CircuitState.HALF_OPEN:
                self._half_open_successes += 1
                if self._half_open_successes >= self.half_open_max_calls:
                    self.state = CircuitState.CLOSED
                    self.failure_count = 0
                    self._half_open_successes = 0
                    logger.info("Circuit breaker: HALF_OPEN -> CLOSED")
            else:
                self.failure_count = 0

    def record_failure(self, generation: int | None = None) -> None:
        """Record failed call."""
        with self._lock:
            if self._is_stale(generation):
                return
            self.failure_count += 1
            self.last_failure_time = time.monotonic()

            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.OPEN
                self._half_open_successes = 0
                logger.warning("Circuit breaker: HALF_OPEN -> OPEN")
            elif self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                logger.warning(f"Circuit breaker: CLOSED -> OPEN (failures={self.failure_count})")

    def release(self, generation: int | None = None) -> None:
        """Hand back a call whose result says nothing about backend health.

        It counts as neither a success nor a failure, so the failure count stays
        put, and a half-open slot is freed for the next probe.
        """
        with self._lock:
            if self._is_stale(generation):
                return
            if self.state == CircuitState.HALF_OPEN and self.half_open_calls > 0:
                self.half_open_calls -= 1


_breakers: dict[str, CircuitBreaker] = {}
_breakers_lock = threading.Lock()
_cb_defaults: dict[str, float | int] = {
    "failure_threshold": 5,
    "recovery_timeout": 30.0,
}


def configure_circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 30.0,
) -> None:
    """Set default thresholds for new circuit breakers. Call once at startup."""
    if failure_threshold <= 0:
        raise ValueError("failure_threshold must be greater than zero")
    if recovery_timeout < 0:
        raise ValueError("recovery_timeout must be non-negative")
    _cb_defaults["failure_threshold"] = failure_threshold
    _cb_defaults["recovery_timeout"] = recovery_timeout


def get_breaker(name: str) -> CircuitBreaker:
    """Return the named CircuitBreaker, creating it on first access (thread-safe).

    Using per-name breakers prevents a failure in one tool (e.g.
    ``get_runtime(include_packages=True)``) from tripping the circuit for unrelated
    tools (e.g. ``fine_tune``).
    """
    with _breakers_lock:
        if name not in _breakers:
            _breakers[name] = CircuitBreaker(
                failure_threshold=int(_cb_defaults["failure_threshold"]),
                recovery_timeout=float(_cb_defaults["recovery_timeout"]),
            )
        return _breakers[name]


def reset_breakers() -> None:
    """Clear all circuit breakers (for testing)."""
    with _breakers_lock:
        _breakers.clear()


def with_circuit_breaker(
    breaker: CircuitBreaker | None = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator to wrap function with a circuit breaker.

    If *breaker* is ``None`` a dedicated breaker keyed by the function name
    is created automatically, so each decorated function has its own
    independent failure budget.
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        cb = breaker if breaker is not None else get_breaker(func.__name__)

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            generation = cb.acquire()
            if generation is None:
                raise RuntimeError(f"Circuit breaker open for {func.__name__}")

            try:
                result = func(*args, **kwargs)
                cb.record_success(generation)
                return result
            except Exception:
                cb.record_failure(generation)
                raise

        return wrapper

    return decorator


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: float = 0.1,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator for retry with exponential backoff and jitter."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception: Exception | None = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        break

                    delay = min(base_delay * (2**attempt), max_delay)
                    delay += random.uniform(-jitter * delay, jitter * delay)
                    logger.debug(
                        f"Retry {attempt + 1}/{max_retries} for {func.__name__} in {delay:.2f}s"
                    )
                    time.sleep(delay)

            raise last_exception  # type: ignore

        return wrapper

    return decorator


async def retry_with_backoff_async(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: float = 0.1,
    **kwargs: Any,
) -> Any:
    """Async retry with exponential backoff, max-delay cap, and jitter.

    Mirrors the behaviour of :func:`retry_with_backoff` for async callables.
    ``max_delay`` caps the exponential growth; ``jitter`` randomises the delay
    within ±jitter*delay to avoid the thundering-herd effect.
    """
    last_exception: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            if attempt == max_retries:
                break

            delay = min(base_delay * (2**attempt), max_delay)
            delay += random.uniform(-jitter * delay, jitter * delay)
            name = getattr(func, "__name__", repr(func))
            logger.debug(f"Retry {attempt + 1}/{max_retries} for {name} in {delay:.2f}s")
            await asyncio.sleep(delay)

    raise last_exception  # type: ignore


@dataclass
class RateLimiter:
    """Token bucket rate limiter (thread-safe)."""

    rate: float = 10.0
    capacity: float = 10.0
    _tokens: float = field(init=False)
    _last_update: float = field(init=False)
    _lock: threading.Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rate <= 0:
            raise ValueError("rate must be greater than zero")
        if self.capacity <= 0:
            raise ValueError("capacity must be greater than zero")
        self._tokens = self.capacity
        self._last_update = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> bool:
        """Try to acquire tokens. Returns True if successful."""
        if tokens <= 0:
            raise ValueError("tokens must be greater than zero")

        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_update
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last_update = now

            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False


@dataclass
class SessionManager:
    """Detect and recover from stale Kubernetes sessions."""

    max_age: float = 300.0
    _timestamps: deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def record_activity(self) -> None:
        """Record session activity."""
        self._timestamps.append(time.monotonic())

    def is_stale(self) -> bool:
        """Check if session appears stale."""
        if not self._timestamps:
            return False
        return time.monotonic() - self._timestamps[-1] > self.max_age


class CallerRateLimiter:
    """One token bucket per caller, so one busy caller cannot starve the others (#727).

    Callers are keyed by the verified token's user. The least recently seen bucket is
    dropped past ``max_callers``; it comes back full, which only matters for a caller
    that has been quiet the longest.
    """

    def __init__(self, rate: float, capacity: float, max_callers: int = 10_000) -> None:
        RateLimiter(rate=rate, capacity=capacity)  # validate like the global bucket
        if capacity < 1:
            # acquire() takes one whole token, so a smaller bucket refuses every call.
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.rate = rate
        self.capacity = capacity
        self.max_callers = max_callers
        self._buckets: OrderedDict[str, RateLimiter] = OrderedDict()
        self._lock = threading.Lock()

    def acquire(self, caller: str) -> bool:
        """Take one token from ``caller``'s bucket. Returns True if successful."""
        with self._lock:
            bucket = self._buckets.get(caller)
            if bucket is None:
                bucket = self._buckets[caller] = RateLimiter(self.rate, self.capacity)
                if len(self._buckets) > self.max_callers:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(caller)
        return bucket.acquire()
