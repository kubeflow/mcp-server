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

from pathlib import Path

import pytest
from fastmcp import FastMCP
from starlette.testclient import TestClient

import kubeflow_mcp
from kubeflow_mcp.core.mcp_card import (
    SERVER_CARD_PATH,
    SERVER_CARD_SCHEMA,
    SERVER_CARD_WELL_KNOWN_PATH,
    build_server_card,
    register_server_card_routes,
)


def _card_client(*, authenticated: bool = False) -> TestClient:
    from kubeflow_mcp.core.auth import APIKeyVerifier

    auth = APIKeyVerifier(expected_token="secret") if authenticated else None
    mcp = FastMCP("test-server", auth=auth)
    register_server_card_routes(mcp)
    return TestClient(mcp.http_app(transport="streamable-http"))


@pytest.mark.parametrize("path", [SERVER_CARD_PATH, SERVER_CARD_WELL_KNOWN_PATH])
def test_server_card_served_on_both_discovery_paths(path: str) -> None:
    """SEP-2127 has not settled on one path, so both must resolve."""
    with _card_client() as client:
        response = client.get(path)

    assert response.status_code == 200
    assert response.json()["name"] == "io.github.kubeflow/mcp-server"


def test_server_card_carries_required_schema_fields() -> None:
    with _card_client() as client:
        card = client.get(SERVER_CARD_PATH).json()

    assert card["$schema"] == SERVER_CARD_SCHEMA
    for field in ("name", "version", "description"):
        assert card.get(field), f"required field '{field}' missing from server card"


def test_server_card_name_uses_reverse_dns_with_single_slash() -> None:
    """The schema requires exactly one slash separating namespace from name."""
    card = build_server_card()

    assert card["name"].count("/") == 1


def test_server_card_omits_primitives() -> None:
    """SEP-2127 excludes tools/resources/prompts: the runtime surface is dynamic."""
    with _card_client() as client:
        card = client.get(SERVER_CARD_PATH).json()

    for excluded in ("tools", "resources", "prompts", "skills"):
        assert excluded not in card


def test_server_card_omits_local_package_metadata() -> None:
    """``packages`` belongs to server.json, not to a .well-known document."""
    with _card_client() as client:
        card = client.get(SERVER_CARD_PATH).json()

    assert "packages" not in card


def test_server_card_advertises_absolute_remote_endpoint() -> None:
    with _card_client() as client:
        card = client.get(SERVER_CARD_PATH).json()

    remotes = card["remotes"]
    assert remotes[0]["type"] == "streamable-http"
    assert remotes[0]["url"].startswith("http")
    assert remotes[0]["url"].endswith("/mcp")


def test_server_card_advertises_the_sse_endpoint_under_the_sse_transport() -> None:
    """A card must not point discovery clients at an endpoint that 404s."""
    card = build_server_card(mcp_url="https://example.com", transport="sse")

    assert card["remotes"] == [{"type": "sse", "url": "https://example.com/sse"}]


def test_server_card_advertises_streamable_http_by_default() -> None:
    card = build_server_card(mcp_url="https://example.com")

    assert card["remotes"] == [{"type": "streamable-http", "url": "https://example.com/mcp"}]


def test_server_card_omits_remotes_for_a_transport_with_no_http_endpoint() -> None:
    card = build_server_card(mcp_url="https://example.com", transport="stdio")

    assert "remotes" not in card


def test_served_card_follows_the_transport_the_server_runs() -> None:
    from kubeflow_mcp.core.mcp_card import register_server_card_routes

    mcp = FastMCP("test-server")
    register_server_card_routes(mcp, transport="sse")
    with TestClient(mcp.http_app(transport="streamable-http")) as client:
        card = client.get(SERVER_CARD_PATH).json()

    assert card["remotes"][0]["type"] == "sse"
    assert card["remotes"][0]["url"].endswith("/sse")


def test_both_card_paths_agree_on_the_remote() -> None:
    from kubeflow_mcp.core.mcp_card import register_server_card_routes

    mcp = FastMCP("test-server")
    register_server_card_routes(mcp, transport="sse")
    with TestClient(mcp.http_app(transport="streamable-http")) as client:
        primary = client.get(SERVER_CARD_PATH).json()
        alias = client.get(SERVER_CARD_WELL_KNOWN_PATH).json()

    assert primary["remotes"] == alias["remotes"]


def test_server_card_omits_remotes_when_url_unknown() -> None:
    """Better to advertise no endpoint than a relative one a crawler cannot use."""
    assert "remotes" not in build_server_card(mcp_url=None)


def test_server_card_sets_cors_and_cache_headers() -> None:
    with _card_client() as client:
        response = client.get(SERVER_CARD_PATH)

    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["cache-control"] == "public, max-age=3600"
    assert response.headers["content-type"].startswith("application/json")


def test_server_card_stays_public_when_auth_is_enabled() -> None:
    """Discovery has to work before the caller holds a credential."""
    with _card_client(authenticated=True) as client:
        assert client.get(SERVER_CARD_PATH).status_code == 200


def test_server_json_is_looked_up_inside_the_package_first() -> None:
    """A pip or container install has no repository root to read from.

    The packaged copy must take priority, otherwise every real deployment
    silently serves the fallback card.
    """
    from kubeflow_mcp.core.mcp_card import _server_json_candidates

    candidates = _server_json_candidates()

    assert candidates[0] == Path(kubeflow_mcp.__file__).resolve().parent / "server.json"
    assert len(candidates) > 1, "a source checkout still needs the repository-root fallback"


def test_server_json_is_force_included_in_the_wheel() -> None:
    """Guards the packaging side of the lookup above.

    The runtime preference for the packaged path is only useful if the build
    actually puts server.json there, so assert the force-include is declared.
    Read as text rather than parsed: ``tomllib`` is 3.11+ and this package
    supports 3.10.
    """
    repo_root = Path(kubeflow_mcp.__file__).resolve().parent.parent
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.exists():  # pragma: no cover - installed package, not a checkout
        pytest.skip("pyproject.toml is not part of an installed package")

    content = pyproject.read_text(encoding="utf-8")

    assert '"server.json" = "kubeflow_mcp/server.json"' in content
    assert "[tool.hatch.build.targets.wheel.force-include]" in content


def test_docker_build_context_includes_server_json() -> None:
    """The wheel build fails outright if force-include cannot find its source.

    The Dockerfile copies files individually, so server.json has to be copied
    before the build step or the image build breaks.
    """
    repo_root = Path(kubeflow_mcp.__file__).resolve().parent.parent
    dockerfile = repo_root / "Dockerfile"
    if not dockerfile.exists():  # pragma: no cover - installed package, not a checkout
        pytest.skip("Dockerfile is not part of an installed package")

    lines = [line.strip() for line in dockerfile.read_text(encoding="utf-8").splitlines()]
    copy_index = next(i for i, line in enumerate(lines) if line.startswith("COPY server.json"))
    build_index = next(i for i, line in enumerate(lines) if "--no-editable" in line)

    assert copy_index < build_index, "server.json must be copied before the wheel is built"


def test_server_card_uses_the_real_identity_when_server_json_is_present() -> None:
    """In this checkout the file resolves, so the card is not the fallback."""
    from kubeflow_mcp.core.mcp_card import _load_server_json

    loaded = _load_server_json()

    assert loaded.get("name") == "io.github.kubeflow/mcp-server"
    assert loaded.get("version")


def test_server_card_falls_back_when_server_json_unreadable(monkeypatch) -> None:
    """A wheel that did not ship server.json still serves a valid card."""
    import kubeflow_mcp.core.mcp_card as mcp_card

    monkeypatch.setattr(mcp_card, "_load_server_json", lambda: {})

    card = mcp_card.build_server_card()

    assert card["name"] == "io.github.kubeflow/mcp-server"
    assert card["version"]
    assert card["description"]
    assert card["$schema"] == SERVER_CARD_SCHEMA
