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

"""Measure the MCP exchanges needed to list training jobs from a fresh session."""

import json
from statistics import median
from time import perf_counter
from typing import Any, TypedDict
from unittest.mock import Mock

import pytest
from fastmcp import Client
from pydantic import BaseModel

from kubeflow_mcp.core import dynamic_tools, policy
from kubeflow_mcp.core.server import create_server
from kubeflow_mcp.trainer.api import discovery
from tests.benchmarks.conftest import OUTPUT_DIR

TARGET = "list_training_jobs"


class _Step(TypedDict):
    name: str
    result_bytes: int


async def _measure(mode: str) -> dict[str, Any]:
    client = Client(
        create_server(clients=["trainer"], persona="readonly", mode=mode), mode="legacy"
    )
    steps: list[_Step] = []

    def record(label: str, result: BaseModel) -> None:
        size = len(result.model_dump_json(by_alias=True, exclude_unset=True).encode())
        steps.append({"name": label, "result_bytes": size})

    async def call(name: str, **arguments: Any) -> dict[str, Any]:
        result = await client.session.call_tool(name, arguments)
        record(name, result)
        assert not result.is_error, result.content
        return json.loads(result.content[0].text)

    start = perf_counter()
    async with client:
        assert client.initialize_result is not None
        record("initialize", client.initialize_result)
        listed = await client.session.list_tools()
        assert not listed.next_cursor
        record("tools/list", listed)
        available = {tool.name for tool in listed.tools}
        if mode == "full":
            assert TARGET in available
            result = await call(TARGET, namespace="default")
        else:
            if mode == "progressive":
                assert {"list_tools", "describe_tools", "execute_tool"} <= available
                categories = await call("list_tools")
                assert "discovery" in categories["categories"]
                candidates = await call("list_tools", prefix="discovery")
                assert TARGET in {tool["name"] for tool in candidates["tools"]}
                schemas = await call("describe_tools", tool_names=[TARGET])
            else:
                assert {"find_tools", "execute_tool"} <= available
                schemas = await call("find_tools", query="list training jobs")
            schema = next(tool for tool in schemas["tools"] if tool["name"] == TARGET)
            assert "namespace" in schema["parameters"]
            result = await call(
                "execute_tool", tool_name=TARGET, arguments={"namespace": "default"}
            )
        elapsed_ms = (perf_counter() - start) * 1000
        assert result["data"] == {"jobs": [], "total": 0, "returned": 0, "has_more": False}

    return {
        "mode": mode,
        "requests": len(steps),
        "result_bytes": sum(step["result_bytes"] for step in steps),
        "result_bytes_by_step": steps,
        "elapsed_ms": elapsed_ms,
    }


@pytest.mark.asyncio
async def test_list_jobs_discovery_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = Mock()
    trainer.list_jobs.return_value = []
    monkeypatch.setattr(policy, "_load_policy_file", lambda: {})
    monkeypatch.setattr(discovery, "get_trainer_client_for_namespace", lambda namespace: trainer)
    monkeypatch.setattr(dynamic_tools._embedding_cache, "get", lambda: (None, None))
    results = []
    rounds = 5
    for mode in ("full", "progressive", "semantic"):
        await _measure(mode)  # Warm imports and library caches before timing fresh sessions.
        samples = [await _measure(mode) for _ in range(rounds)]
        if mode == "progressive":
            # Listing categories and listing the discovery tools are separate requests.
            names = [step["name"] for step in samples[0]["result_bytes_by_step"]]
            assert names.count("list_tools") == 2
        times = [sample.pop("elapsed_ms") for sample in samples]
        assert all(sample == samples[0] for sample in samples)
        results.append({**samples[0], "rounds": rounds, "median_elapsed_ms": median(times)})
    assert trainer.list_jobs.call_count == len(results) * (rounds + 1)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "discovery_workflow.json").write_text(json.dumps(results, indent=2) + "\n")
