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

"""MCP prompt surface snapshot test.

Snapshots ``prompts/list`` for every built-in persona (prompt names, argument
names and whether they are required) into a committed baseline, next to the
tool schema snapshot. Prompt names and arguments are what users type as slash
commands, so they are held to the same stability rule as tool schemas.

Human-readable text (titles, descriptions) is left out so wording edits do not
churn the baseline. To update it after an intentional, approved change:

    UPDATE_SCHEMA_SNAPSHOT=1 uv run pytest tests/conformance/prompt_list_snapshot_test.py
"""

import difflib
import json
import os
import pathlib
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from fastmcp import Client

from kubeflow_mcp.core.policy import (
    PERSONAS,
    _get_cached_policy,
    get_effective_persona,
    set_effective_persona,
)
from kubeflow_mcp.core.server import create_server

SNAPSHOT_PATH = pathlib.Path(__file__).parent / "snapshots" / "prompts_list.json"

_UPDATE_ENV = "UPDATE_SCHEMA_SNAPSHOT"


@pytest.fixture
def _restore_persona() -> Iterator[None]:
    """create_server() mutates the process-global persona; restore it."""
    previous = get_effective_persona()
    yield
    set_effective_persona(previous)


@pytest.fixture
def _no_policy_file() -> Iterator[None]:
    """Ignore the developer's ~/.kf-mcp-policy.yaml so it cannot reshape the baseline."""
    _get_cached_policy.cache_clear()
    with patch("kubeflow_mcp.core.policy._get_policy_paths", return_value=[]):
        yield
    _get_cached_policy.cache_clear()


async def _build_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for persona in PERSONAS:
        async with Client(create_server(persona=persona)) as client:
            prompts = await client.list_prompts()
            completions = client.server_capabilities.completions is not None
        snapshot[persona] = {
            "completions": completions,
            "prompts": {
                prompt.name: [
                    {"name": arg.name, "required": bool(arg.required)}
                    for arg in prompt.arguments or []
                ]
                for prompt in sorted(prompts, key=lambda p: p.name)
            },
        }
    return snapshot


async def test_prompt_list_matches_snapshot(_restore_persona: None, _no_policy_file: None) -> None:
    """Fail with a diff if the prompts/list surface drifts from the baseline."""
    current = json.dumps(await _build_snapshot(), indent=2, sort_keys=True) + "\n"

    if os.environ.get(_UPDATE_ENV) == "1":
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text(current, encoding="utf-8")
        return

    assert SNAPSHOT_PATH.exists(), f"Prompt snapshot baseline not found: {SNAPSHOT_PATH}"
    baseline = SNAPSHOT_PATH.read_text(encoding="utf-8")
    if current == baseline:
        return

    diff = "\n".join(
        difflib.unified_diff(
            baseline.splitlines(),
            current.splitlines(),
            fromfile="baseline (committed)",
            tofile="current (prompts/list)",
            lineterm="",
        )
    )
    pytest.fail(
        "MCP prompt surface changed.\n\n"
        f"{diff}\n\n"
        "Prompt names and arguments are a user-facing contract (slash commands).\n"
        "If this change is intentional and approved, refresh the baseline with:\n\n"
        "    UPDATE_SCHEMA_SNAPSHOT=1 uv run pytest tests/conformance/prompt_list_snapshot_test.py\n\n"
        "and commit the updated snapshot alongside your change."
    )
