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

"""Latency of short tool calls while long-running waits are in flight."""

import threading
import time
from collections.abc import Callable
from types import SimpleNamespace

import anyio
import pytest
from fastmcp import Client

from kubeflow_mcp.core.long_running import MAX_CONCURRENT_BLOCKING_CALLS
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.server import create_server
from kubeflow_mcp.trainer.api import monitoring

SAMPLES = 100
# Far above a normal sample (about 1 ms). A call starved of threads fails the run
# instead of waiting for the held waits to expire and being counted as one outlier.
SAMPLE_TIMEOUT_S = 5
HOLD_S = 30


class _HeldWait:
    """A wait_for_job_status that blocks until released, like a job still running."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.entered = 0
        self.expired = 0

    def wait_for_job_status(self, *, name, status, timeout, polling_interval, callbacks):
        with self.lock:
            self.entered += 1
        if not self.release.wait(HOLD_S):
            with self.lock:
                self.expired += 1
        return SimpleNamespace(name=name, status="Complete")


async def _measure(waits: int, held: _HeldWait) -> list[float]:
    samples_ms: list[float] = []
    async with Client(create_server(persona="platform-admin")) as client:
        async with anyio.create_task_group() as tg:
            try:
                for _ in range(waits):
                    tg.start_soon(client.call_tool, "wait_for_training", {"name": "job-1"})
                running = min(waits, MAX_CONCURRENT_BLOCKING_CALLS)
                with anyio.fail_after(30):
                    while held.entered < running:
                        await anyio.sleep(0.005)
                for _ in range(SAMPLES):
                    start = time.perf_counter()
                    with anyio.fail_after(SAMPLE_TIMEOUT_S):
                        await client.call_tool("get_server_logs", {"limit": 1})
                    samples_ms.append((time.perf_counter() - start) * 1_000)
                # Every sample must have run while all the waits were still held.
                assert held.expired == 0
            finally:
                held.release.set()
    return samples_ms


@pytest.mark.parametrize("waits", [0, 40, 100])
def test_tool_latency_while_waits_run(
    record_latency_samples: Callable[[str, list[float]], None],
    monkeypatch: pytest.MonkeyPatch,
    waits: int,
) -> None:
    held = _HeldWait()
    monkeypatch.setattr(monitoring, "get_trainer_client_for_namespace", lambda _ns=None: held)
    monkeypatch.setattr(monitoring, "check_namespace_allowed", lambda _ns: None)
    previous = get_effective_persona()
    try:
        samples_ms = anyio.run(_measure, waits, held)
    finally:
        set_effective_persona(previous)

    record_latency_samples(f"get_server_logs_with_{waits}_waits_in_flight", samples_ms)
