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

"""Semantic-mode routing against a stored baseline (see golden/routing.yaml)."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from kubeflow_mcp.core import dynamic_tools
from kubeflow_mcp.core.server import create_server

ROUTING = yaml.safe_load((Path(__file__).parent / "golden" / "routing.yaml").read_text("utf-8"))


@pytest.fixture(autouse=True)
def _ignore_home_policy() -> Iterator[None]:
    """A developer's ~/.kf-mcp-policy.yaml must not change the tools these tests see."""
    with patch("kubeflow_mcp.core.policy._get_cached_policy", return_value={}):
        yield


def test_routing_matches_baseline() -> None:
    create_server(persona="platform-admin", mode="semantic")
    changed = []
    got = []
    # Keyword fallback only, so the result does not depend on sentence-transformers.
    with patch.object(dynamic_tools._embedding_cache, "get", return_value=(None, None)):
        for query, expected, baseline in ROUTING["queries"]:
            names = [t["name"] for t in dynamic_tools.find_tools(query, top_k=3)["tools"]]
            hit = "top1" if names[:1] == [expected] else "top3" if expected in names else "miss"
            got.append(hit)
            if hit != baseline:
                changed.append(f"{query!r}: {baseline} -> {hit} (expected {expected}, got {names})")

    top1 = got.count("top1")
    top3 = top1 + got.count("top3")
    assert not changed, "\n".join(
        [f"top-1 {top1}, top-3 {top3} of {len(got)}; changed from routing.yaml:", *changed]
    )


def test_every_routing_target_is_a_tool() -> None:
    create_server(persona="platform-admin", mode="semantic")
    unknown = {tool for _, tool, _ in ROUTING["queries"]} - set(dynamic_tools.TOOL_REGISTRY)
    assert not unknown, f"routing.yaml names tools the server does not register: {unknown}"
