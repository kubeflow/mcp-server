# Copyright The Kubeflow Authors.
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

"""Module contract, persona, and instruction tests for the semantic client."""

import inspect
from pathlib import Path

import pytest

from kubeflow_mcp.common.constants import SDK_COMPATIBILITY, TOOL_NEXT_HINTS, TOOL_TO_PHASE
from kubeflow_mcp.core.policy import DESTRUCTIVE_TOOLS, get_allowed_tools
from kubeflow_mcp.core.server import CLIENT_MODULES, _build_server_instructions
from kubeflow_mcp.semantic import (
    CLIENT_RESOURCES,
    CLIENT_TOOL_ANNOTATIONS,
    CLIENT_TOOL_DESCRIPTIONS,
    INSTRUCTION_SECTIONS,
    MODULE_INFO,
    PHASE_TO_SECTION,
    SECTION_ORDER,
    TOOLS,
)

TOOL_NAMES = {t.__name__ for t in TOOLS}
READ_TOOLS = {
    "list_semantic_models",
    "get_semantic_model",
    "check_semantic_drift",
    "get_semantic_model_events",
    "list_semantic_metrics",
    "list_semantic_dimensions",
    "preview_semantic_sql",
    "query_semantic_metric",
}
MUTATING_TOOLS = {
    "create_semantic_model",
    "update_semantic_model",
    "delete_semantic_model",
}
ANNOTATION_KEYS = {
    "title",
    "readOnlyHint",
    "destructiveHint",
    "idempotentHint",
    "openWorldHint",
    "tags",
}


class TestModuleContract:
    def test_registered_with_the_server(self) -> None:
        assert CLIENT_MODULES["semantic"] == "kubeflow_mcp.semantic"

    def test_tools_match_issue_751(self) -> None:
        assert TOOL_NAMES == READ_TOOLS | MUTATING_TOOLS
        assert len(TOOLS) == 11

    def test_every_tool_has_description_and_annotations(self) -> None:
        assert set(CLIENT_TOOL_DESCRIPTIONS) == TOOL_NAMES
        assert set(CLIENT_TOOL_ANNOTATIONS) == TOOL_NAMES
        for name, annotation in CLIENT_TOOL_ANNOTATIONS.items():
            assert ANNOTATION_KEYS <= set(annotation), name

    def test_every_tool_has_phase_tag_and_hint(self) -> None:
        for name in TOOL_NAMES:
            phase = TOOL_TO_PHASE[name]
            assert phase.startswith("semantic_"), name
            assert phase in CLIENT_TOOL_ANNOTATIONS[name]["tags"], name
            assert name in TOOL_NEXT_HINTS, name

    def test_read_only_hints(self) -> None:
        for name in READ_TOOLS:
            assert CLIENT_TOOL_ANNOTATIONS[name]["readOnlyHint"] is True, name
        for name in MUTATING_TOOLS:
            assert CLIENT_TOOL_ANNOTATIONS[name]["readOnlyHint"] is False, name

    def test_mutating_tools_have_confirm_gate(self) -> None:
        for tool in TOOLS:
            if tool.__name__ in MUTATING_TOOLS:
                param = inspect.signature(tool).parameters["confirmed"]
                assert param.default is False, tool.__name__

    def test_update_and_delete_are_marked_destructive(self) -> None:
        for name in ("update_semantic_model", "delete_semantic_model"):
            assert CLIENT_TOOL_ANNOTATIONS[name]["destructiveHint"] is True, name
            assert CLIENT_TOOL_DESCRIPTIONS[name].startswith("[DESTRUCTIVE]"), name
            assert name in DESTRUCTIVE_TOOLS, name

    def test_destructive_set_matches_hints(self) -> None:
        for name in TOOL_NAMES:
            hint = CLIENT_TOOL_ANNOTATIONS[name]["destructiveHint"]
            assert hint is (name in DESTRUCTIVE_TOOLS), name

    def test_hints_never_skip_preview(self) -> None:
        for name in TOOL_NAMES:
            assert "confirmed=True" not in TOOL_NEXT_HINTS[name], name

    def test_sdk_compatibility_entry(self) -> None:
        entry = SDK_COMPATIBILITY["clients"]["semantic"]
        assert entry["status"] == MODULE_INFO["status"] == "implemented"
        assert entry["sdk_client"] == MODULE_INFO["sdk_client"]

    def test_resource_files_exist(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for uri, (path, _) in CLIENT_RESOURCES.items():
            assert uri.startswith("semantic://guides/"), uri
            assert (root / path).is_file(), path


class TestPersonas:
    @pytest.fixture(autouse=True)
    def _isolated_empty_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep built-in persona assertions isolated from any developer ~/.kf-mcp-policy.yaml."""
        monkeypatch.setattr("kubeflow_mcp.core.policy._load_policy_file", lambda: {})

    def test_readonly_gets_only_read_tools(self) -> None:
        allowed = get_allowed_tools("readonly")
        assert allowed is not None
        assert READ_TOOLS <= allowed
        assert not (MUTATING_TOOLS & allowed)

    def test_data_scientist_can_create_but_not_update_or_delete(self) -> None:
        allowed = get_allowed_tools("data-scientist")
        assert allowed is not None
        assert "create_semantic_model" in allowed
        assert "update_semantic_model" not in allowed
        assert "delete_semantic_model" not in allowed

    def test_ml_engineer_gets_all_semantic_tools(self) -> None:
        allowed = get_allowed_tools("ml-engineer")
        assert allowed is not None
        assert TOOL_NAMES <= allowed

    def test_platform_admin_is_unrestricted(self) -> None:
        assert get_allowed_tools("platform-admin") is None


class TestInstructions:
    @pytest.fixture(autouse=True)
    def _isolated_empty_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("kubeflow_mcp.core.policy._load_policy_file", lambda: {})

    def test_instruction_sections_surface_for_personas(self) -> None:
        import kubeflow_mcp.semantic as semantic_mod

        assert set(PHASE_TO_SECTION.values()) == set(SECTION_ORDER) == set(INSTRUCTION_SECTIONS)

        ro = _build_server_instructions({"semantic": semantic_mod}, "readonly", "full")
        assert "KUBEFLOW SEMANTIC OPERATOR" in ro
        assert "SEMANTIC QUERY PLANE" in ro
        assert "SEMANTIC MODEL LIFECYCLE" not in ro

        ds = _build_server_instructions({"semantic": semantic_mod}, "data-scientist", "full")
        assert "SEMANTIC MODEL LIFECYCLE" in ds
        assert "semantic://guides/workflow-patterns" in ds
