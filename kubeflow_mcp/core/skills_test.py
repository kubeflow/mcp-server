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

"""Tests for Agent Skills catalog loading and the SEP-2640 extension."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastmcp import Client, FastMCP
from mcp.shared.exceptions import MCPError
from pydantic import TypeAdapter
from starlette.testclient import TestClient

import kubeflow_mcp.core.skills as skills_module
from kubeflow_mcp.core import auth
from kubeflow_mcp.core.resources import register_resources, resolve_resource_path
from kubeflow_mcp.core.server import create_server
from kubeflow_mcp.core.skills import (
    MAX_SKILL_RESOURCES,
    MAX_SKILL_TOTAL_BYTES,
    SKILLS_EXTENSION_ID,
    SkillsGetParams,
    SkillsGetRequest,
    SkillsListParams,
    SkillsListRequest,
    SkillValidationError,
    load_skills,
    mime_type_for_path,
    parse_skill_frontmatter,
    register_skills,
    resolve_skill_catalog_file,
    validate_skill_frontmatter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_MD = """---
name: {name}
description: {description}
---

# {title}

Instructions.
"""


def _write_skill(
    root: Path,
    relative: str,
    *,
    frontmatter: dict[str, Any] | None = None,
    files: dict[str, str | bytes] | None = None,
) -> Path:
    skill_dir = root / relative
    skill_dir.mkdir(parents=True, exist_ok=True)
    name = skill_dir.name
    meta = {"name": name, "description": f"{name} description"}
    if frontmatter is not None:
        meta = frontmatter
    content = "---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n\n# Body\n"
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    for relative_file, file_content in (files or {}).items():
        path = skill_dir / relative_file
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(file_content, bytes):
            path.write_bytes(file_content)
        else:
            path.write_text(file_content, encoding="utf-8")
    return skill_dir


def _list_request() -> SkillsListRequest:
    return SkillsListRequest(params=SkillsListParams())


def _get_request(uri: str) -> SkillsGetRequest:
    return SkillsGetRequest(params=SkillsGetParams(uri=uri))


class TestFrontmatter:
    def test_parses_yaml_frontmatter_and_body(self) -> None:
        text = "---\nname: demo\ndescription: Demo skill\nmetadata:\n  owner: team\n---\n\n# Demo\n"
        frontmatter, body = parse_skill_frontmatter(text)

        assert frontmatter == {
            "name": "demo",
            "description": "Demo skill",
            "metadata": {"owner": "team"},
        }
        assert body.strip() == "# Demo"

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("no frontmatter", "begin with"),
            ("---\nname: demo\n", "closing"),
            ("---\n- a\n- b\n---\n", "mapping"),
            ("---\nname: [unterminated\n---\n", "invalid YAML"),
            ("---\nmetadata:\n  when: 2026-01-01\n---\n", "non-JSON"),
            ("---\nmetadata:\n  ratio: .nan\n---\n", "non-JSON"),
            ("---\nmetadata:\n  x: &x [*x]\n---\n", "cyclic"),
        ],
    )
    def test_rejects_malformed_frontmatter(self, text: str, message: str) -> None:
        with pytest.raises(SkillValidationError, match=message):
            parse_skill_frontmatter(text)

    def test_allows_shared_non_cyclic_yaml_aliases(self) -> None:
        text = "---\nname: demo\ndescription: Demo\nmetadata:\n  a: &a [1, 2]\n  b: *a\n---\n"
        frontmatter, _ = parse_skill_frontmatter(text)
        assert frontmatter["metadata"] == {"a": [1, 2], "b": [1, 2]}

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "Upper",
            "-leading",
            "trailing-",
            "double--hyphen",
            "under_score",
            "a" * 65,
        ],
    )
    def test_rejects_invalid_names(self, name: str) -> None:
        with pytest.raises(SkillValidationError, match="name"):
            validate_skill_frontmatter({"name": name, "description": "ok"}, "demo")

    def test_rejects_name_directory_mismatch(self) -> None:
        with pytest.raises(SkillValidationError, match="directory name"):
            validate_skill_frontmatter(
                {"name": "other", "description": "ok"},
                "demo",
            )

    @pytest.mark.parametrize(
        "frontmatter",
        [
            {"name": "demo"},
            {"name": "demo", "description": "   "},
            {"name": "demo", "description": "x" * 1025},
            {"name": "demo", "description": "ok", "license": 1},
            {"name": "demo", "description": "ok", "compatibility": ""},
            {"name": "demo", "description": "ok", "compatibility": "x" * 501},
            {"name": "demo", "description": "ok", "metadata": {"k": 1}},
            {"name": "demo", "description": "ok", "allowed-tools": ["bash"]},
        ],
    )
    def test_rejects_invalid_required_or_optional_fields(self, frontmatter: dict[str, Any]) -> None:
        with pytest.raises(SkillValidationError):
            validate_skill_frontmatter(frontmatter, "demo")

    def test_accepts_optional_fields(self) -> None:
        validate_skill_frontmatter(
            {
                "name": "demo-skill",
                "description": "ok",
                "license": "Apache-2.0",
                "compatibility": "Requires kubeflow-mcp",
                "metadata": {"homepage": "https://example.com"},
                "allowed-tools": "read_file write_file",
            },
            "demo-skill",
        )

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("SKILL.md", "text/markdown"),
            ("references/guide.md", "text/markdown"),
            ("scripts/run.py", "text/x-python"),
            ("data.json", "application/json"),
            ("config.yaml", "application/yaml"),
            ("notes.txt", "text/plain"),
            ("blob.bin", "application/octet-stream"),
        ],
    )
    def test_mime_types(self, path: str, expected: str) -> None:
        assert mime_type_for_path(path) == expected


class TestDiscovery:
    def test_discovers_repository_catalog(self) -> None:
        skills, complete = load_skills()

        assert complete is True
        training = next(skill for skill in skills if skill.name == "kubeflow-training")
        assert training.uri == "skill://kubeflow-training/SKILL.md"
        assert training.frontmatter["license"] == "Apache-2.0"
        uris = [resource.uri for resource in training.resources]
        assert uris[0] == training.uri
        assert "skill://kubeflow-training/references/troubleshooting.md" in uris
        assert len(training.resources) == 4
        for resource in training.resources:
            assert resource.digest == ("sha256:" + hashlib.sha256(resource.content).hexdigest())
            assert resource.size == len(resource.content)

    def test_nested_skill_files_are_complete_for_both_entries(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "outer", files={"notes.md": "outer notes"})
        _write_skill(
            tmp_path,
            "outer/nested/inner",
            files={"references/guide.md": "nested guide"},
        )

        skills, complete = load_skills([tmp_path])

        assert complete is True
        by_uri = {skill.uri: skill for skill in skills}
        assert set(by_uri) == {
            "skill://outer/SKILL.md",
            "skill://outer/nested/inner/SKILL.md",
        }
        outer_uris = {resource.uri for resource in by_uri["skill://outer/SKILL.md"].resources}
        assert "skill://outer/nested/inner/SKILL.md" in outer_uris
        assert "skill://outer/nested/inner/references/guide.md" in outer_uris
        inner_uris = {
            resource.uri for resource in by_uri["skill://outer/nested/inner/SKILL.md"].resources
        }
        assert inner_uris == {
            "skill://outer/nested/inner/SKILL.md",
            "skill://outer/nested/inner/references/guide.md",
        }
        entry = by_uri["skill://outer/SKILL.md"].to_entry()
        assert entry["frontmatter"]["name"] == "outer"
        assert len(entry["resources"]) == len(outer_uris)

    def test_invalid_skill_is_skipped_and_marks_catalog_incomplete(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "good")
        _write_skill(
            tmp_path,
            "bad",
            frontmatter={"name": "wrong", "description": "mismatch"},
        )

        skills, complete = load_skills([tmp_path])

        assert complete is False
        assert [skill.name for skill in skills] == ["good"]

    def test_missing_root_and_empty_roots_are_incomplete(self, tmp_path: Path) -> None:
        assert load_skills([tmp_path / "missing"]) == ([], False)
        assert load_skills([]) == ([], False)

    def test_duplicate_uris_are_skipped(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "demo")

        skills, complete = load_skills([tmp_path, tmp_path])

        assert complete is False
        assert len(skills) == 1

    def test_enforces_resource_count_and_total_size_limits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert MAX_SKILL_RESOURCES == 512
        assert MAX_SKILL_TOTAL_BYTES == 16 * 1024 * 1024

        root = tmp_path / "count"
        _write_skill(root, "many", files={"a.txt": "a", "b.txt": "b"})
        monkeypatch.setattr(skills_module, "MAX_SKILL_RESOURCES", 2)
        assert load_skills([root]) == ([], False)

        monkeypatch.setattr(skills_module, "MAX_SKILL_RESOURCES", 512)
        size_root = tmp_path / "size"
        _write_skill(size_root, "large", files={"big.txt": "x" * 200})
        monkeypatch.setattr(skills_module, "MAX_SKILL_TOTAL_BYTES", 200)
        assert load_skills([size_root]) == ([], False)


class TestRegistration:
    async def test_resource_metadata_and_content(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "demo", files={"references/guide.md": "# Guide\nsteps\n"})
        mcp = FastMCP("skills-test")
        assert register_skills(mcp, [tmp_path]) is True

        async with Client(mcp) as client:
            resources = {str(resource.uri): resource for resource in await client.list_resources()}
            assert "skill://demo/SKILL.md" in resources
            assert "skill://demo/references/guide.md" in resources
            skill_resource = resources["skill://demo/SKILL.md"]
            assert skill_resource.name == "demo"
            assert skill_resource.description == "demo description"
            assert skill_resource.mime_type == "text/markdown"

            contents = await client.read_resource("skill://demo/references/guide.md")
            assert len(contents) == 1
            assert contents[0].mime_type == "text/markdown"
            assert contents[0].text.splitlines() == ["# Guide", "steps"]

            with pytest.raises(MCPError) as exc_info:
                await client.read_resource("skill://missing/SKILL.md")
            assert exc_info.value.error.code == -32602

    @pytest.mark.parametrize("persona", ["readonly", "data-scientist"])
    async def test_skills_are_visible_for_all_personas(self, persona: str) -> None:
        async with Client(create_server(persona=persona)) as client:
            resources = {str(resource.uri) for resource in await client.list_resources()}
            assert "skill://kubeflow-training/SKILL.md" in resources
            contents = await client.read_resource("skill://kubeflow-training/SKILL.md")
            assert "Kubeflow Training" in contents[0].text

    async def test_binary_support_file_is_returned_as_blob(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "demo", files={"blob.bin": b"\x00\xff"})
        mcp = FastMCP("skills-test")
        register_skills(mcp, [tmp_path])

        async with Client(mcp) as client:
            resources = {str(resource.uri): resource for resource in await client.list_resources()}
            assert resources["skill://demo/blob.bin"].mime_type == "application/octet-stream"
            contents = await client.read_resource("skill://demo/blob.bin")
            assert base64.b64decode(contents[0].blob) == b"\x00\xff"

    async def test_extension_advertises_capability_and_methods(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "demo", files={"references/guide.md": "# Guide\nsteps"})
        mcp = FastMCP("skills-test")
        register_skills(mcp, [tmp_path])

        async with Client(mcp) as client:
            await client.list_resources()
            capabilities = client.server_capabilities
            assert capabilities is not None
            assert capabilities.resources is not None
            assert capabilities.extensions is not None
            assert capabilities.extensions[SKILLS_EXTENSION_ID] == {}

            result = await client.session.send_request(_list_request(), TypeAdapter(dict))
            assert "nextCursor" not in result
            assert result["ttlMs"] == 0
            assert result["cacheScope"] == "private"
            entries = result["skills"]
            assert len(entries) == 1
            entry = entries[0]
            assert entry["uri"] == "skill://demo/SKILL.md"
            assert entry["frontmatter"] == {
                "name": "demo",
                "description": "demo description",
            }
            assert {item["uri"] for item in entry["resources"]} == {
                "skill://demo/SKILL.md",
                "skill://demo/references/guide.md",
            }

            fetched = await client.session.send_request(
                _get_request("skill://demo/SKILL.md"), TypeAdapter(dict)
            )
            assert fetched["skill"] == entry
            assert fetched["ttlMs"] == 0
            assert fetched["cacheScope"] == "private"

            with pytest.raises(MCPError) as exc_info:
                await client.session.send_request(
                    _get_request("skill://missing/SKILL.md"), TypeAdapter(dict)
                )
            assert exc_info.value.error.code == -32602

    async def test_legacy_trainer_resources_resolve_to_skill_files(self) -> None:
        mcp = FastMCP("skills-test")
        assert register_skills(mcp) is True

        import kubeflow_mcp.trainer as trainer_module

        for _uri, (filename, _description) in trainer_module.CLIENT_RESOURCES.items():
            resolved = resolve_resource_path(trainer_module.__file__, filename)
            assert resolved is not None
            assert resolved == resolve_skill_catalog_file(filename)
            assert resolved.is_file()

        assert register_resources(mcp, {"trainer": trainer_module}) is True

        async with Client(mcp) as client:
            for uri, (filename, _description) in trainer_module.CLIENT_RESOURCES.items():
                legacy = await client.read_resource(uri)
                skill_uri = "skill://" + filename.removeprefix("skills/")
                skill_content = await client.read_resource(skill_uri)
                assert legacy[0].text.splitlines() == skill_content[0].text.splitlines()

    async def test_server_registers_skills_and_fails_readiness_when_invalid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mcp = create_server()
        async with Client(mcp) as client:
            resources = {str(resource.uri) for resource in await client.list_resources()}
            assert "skill://kubeflow-training/SKILL.md" in resources
            result = await client.session.send_request(_list_request(), TypeAdapter(dict))
            assert result["skills"][0]["uri"] == "skill://kubeflow-training/SKILL.md"

        with TestClient(create_server().http_app(transport="streamable-http")) as client:
            assert client.get("/ready").status_code == 200

        monkeypatch.setattr(skills_module, "discover_skill_roots", lambda: [])
        with TestClient(create_server().http_app(transport="streamable-http")) as client:
            assert client.get("/ready").status_code == 503

    def test_catalog_manifests_are_consistent(self) -> None:
        plugin_dir = REPO_ROOT / "plugins" / "kubeflow-training"
        plugin = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
        assert plugin["$schema"] == ("https://agent-plugins.org/schemas/1.1.0/plugin.schema.json")
        assert plugin["name"] == "kubeflow-training"
        assert plugin["license"] == "Apache-2.0"

        server_config = json.loads((plugin_dir / "mcp.json").read_text(encoding="utf-8"))
        assert server_config["$schema"] == (
            "https://agent-plugins.org/schemas/1.1.0/mcp.schema.json"
        )
        server = server_config["mcpServers"]["kubeflow"]
        assert server["type"] == "stdio"
        assert server["command"] == "kubeflow-mcp"
        assert server["args"] == ["serve", "--transport", "stdio", "--persona", "data-scientist"]

        for marketplace_path in (
            REPO_ROOT / ".agents" / "plugins" / "marketplace.json",
            REPO_ROOT / ".claude-plugin" / "marketplace.json",
        ):
            marketplace = json.loads(marketplace_path.read_text(encoding="utf-8"))
            assert any(entry["name"] == "kubeflow-training" for entry in marketplace["plugins"])


class TestHTTPAuth:
    @staticmethod
    def _headers(token: str | None, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if session_id is not None:
            headers["Mcp-Session-Id"] = session_id
        return headers

    def _post(
        self,
        client: TestClient,
        payload: dict[str, Any],
        *,
        token: str | None,
        session_id: str | None = None,
    ):
        return client.post(
            "/mcp",
            headers=self._headers(token, session_id),
            json=payload,
        )

    def test_skill_methods_and_resources_require_auth(self) -> None:
        mcp = create_server(auth_provider=auth.APIKeyVerifier(expected_token="secret"))
        with TestClient(mcp.http_app(transport="streamable-http")) as client:
            for payload in (
                {"jsonrpc": "2.0", "id": 1, "method": "skills/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "resources/read",
                    "params": {"uri": "skill://kubeflow-training/SKILL.md"},
                },
            ):
                assert self._post(client, payload, token=None).status_code == 401

            init = self._post(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "skills-auth-test", "version": "0"},
                    },
                },
                token="secret",
            )
            assert init.status_code == 200
            session_id = init.headers.get("mcp-session-id")
            assert session_id

            self._post(
                client,
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                token="secret",
                session_id=session_id,
            )
            listed = self._post(
                client,
                {"jsonrpc": "2.0", "id": 3, "method": "skills/list", "params": {}},
                token="secret",
                session_id=session_id,
            )
            assert listed.status_code == 200
            assert "skill://kubeflow-training/SKILL.md" in listed.text

            read = self._post(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "resources/read",
                    "params": {"uri": "skill://kubeflow-training/SKILL.md"},
                },
                token="secret",
                session_id=session_id,
            )
            assert read.status_code == 200
            assert "Kubeflow Training" in read.text
