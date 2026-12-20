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

"""MCP Server Card for pre-connect HTTP discovery (SEP-2127).

A Server Card is a small, static JSON document that lets a client learn who
this server is and where to connect *before* paying for a full initialization
handshake.

Two deliberate choices, both taken from the SEP:

**No primitives.** SEP-2127 excludes tools, resources, and prompts from the
card by design. The surface this server exposes varies by persona, policy
file, and which client modules loaded, so a static document cannot represent
it honestly. Worse, a client that trusted a static tool list for an
access-control decision would be trusting a document that the runtime is free
to contradict. Primitives stay discoverable through ``tools/list`` with the
caller's own identity attached.

**Derived from server.json.** The SEP defines the card as ``server.json``
minus ``packages`` and with its own ``$schema``. Reading the repository's
existing ``server.json`` keeps the registry entry and the served card from
drifting apart, instead of maintaining the same identity in two places.

The card is served at two paths because the spec has not settled on one:

- ``/mcp/server-card`` — the MCP endpoint URL plus ``/server-card``, the
  default reserved by the current SEP-2127 draft.
- ``/.well-known/mcp-server-card`` — the ``.well-known`` URI written into the
  SEP body, and the suffix queued for IANA registration.

Serving both costs one extra route and keeps the server readable by clients
written against either revision. Both are unauthenticated: the card carries
only public metadata, and discovery is the one thing that has to work before
a caller holds a credential.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from kubeflow_mcp import __version__

logger = logging.getLogger(__name__)

SERVER_CARD_SCHEMA = "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json"

# The SEP-2127 draft reserves the MCP endpoint URL plus "/server-card"; the SEP
# body documents a .well-known URI. Both are served until the spec converges.
# The HTTP endpoint each transport actually serves, as (remote type, path).
# stdio is absent: it serves no HTTP endpoint, so there is nothing to
# advertise even though these routes would not be mounted in that mode.
_TRANSPORT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "streamable-http": ("streamable-http", "/mcp"),
    "http": ("streamable-http", "/mcp"),
    "sse": ("sse", "/sse"),
}

SERVER_CARD_PATH = "/mcp/server-card"
SERVER_CARD_WELL_KNOWN_PATH = "/.well-known/mcp-server-card"

# Server cards are public, immutable-ish metadata: cache them and let browser
# clients read them cross-origin.
_CARD_HEADERS = {
    "Cache-Control": "public, max-age=3600",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET",
    "Access-Control-Allow-Headers": "Content-Type",
}

# Fallback identity, used only when server.json cannot be read (e.g. an
# installed wheel that did not ship it). Keep in sync with server.json.
_FALLBACK_NAME = "io.github.kubeflow/mcp-server"
_FALLBACK_TITLE = "Kubeflow MCP Server"
_FALLBACK_DESCRIPTION = (
    "AI-assisted Kubeflow Training via Model Context Protocol — plan, submit, "
    "monitor, and manage TrainJobs."
)
_FALLBACK_REPOSITORY = {
    "url": "https://github.com/kubeflow/mcp-server",
    "source": "github",
}

# Fields the Server Card shares with server.json. "packages" is deliberately
# absent: it describes how to run a local server, which SEP-2127 keeps out of
# .well-known for both RFC 8615 and security reasons.
_INHERITED_FIELDS = ("name", "version", "description", "title", "websiteUrl", "repository", "icons")


def _server_json_candidates() -> tuple[Path, ...]:
    """Paths where ``server.json`` may live, in priority order.

    The packaged copy comes first: wheels and the container image ship
    ``server.json`` inside the package (see ``force-include`` in
    ``pyproject.toml``), and those are the only places a real deployment can
    read it from. The repository root is the fallback, which is what an
    editable install or a source checkout resolves to — force-include does not
    materialize a file in the working tree.
    """
    package_root = Path(__file__).resolve().parent.parent
    return (
        package_root / "server.json",
        package_root.parent / "server.json",
    )


@lru_cache(maxsize=1)
def _load_server_json() -> dict[str, Any]:
    """Read server.json once, tolerating its absence."""
    candidates = _server_json_candidates()
    for path in candidates:
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            continue
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read %s (%s), using fallback identity", path, exc)
            return {}

        if not isinstance(data, dict):
            logger.warning("%s is not a JSON object, ignoring it", path)
            return {}
        return data

    logger.debug(
        "server.json not found in any of %s, using fallback identity",
        ", ".join(str(path) for path in candidates),
    )
    return {}


def build_server_card(
    mcp_url: str | None = None, transport: str = "streamable-http"
) -> dict[str, Any]:
    """Build the SEP-2127 Server Card.

    Args:
        mcp_url: Absolute base URL of the server, used to populate
            ``remotes``. Omitted when the public URL is unknown, since a
            relative URL there would be useless to the aggregators the card
            exists to serve.
        transport: The transport this server is actually running. The card
            must advertise the endpoint that exists, so a server started with
            ``--transport sse`` advertises its SSE endpoint rather than a
            Streamable HTTP one it does not serve.

    Returns:
        A Server Card dict. Never contains tools, resources, or prompts.
    """
    source = _load_server_json()

    card: dict[str, Any] = {"$schema": SERVER_CARD_SCHEMA}
    for field in _INHERITED_FIELDS:
        value = source.get(field)
        if value is not None:
            card[field] = value

    # Required fields must be present even when server.json is unavailable.
    card.setdefault("name", _FALLBACK_NAME)
    card.setdefault("version", __version__)
    card.setdefault("description", _FALLBACK_DESCRIPTION)
    card.setdefault("title", _FALLBACK_TITLE)
    card.setdefault("repository", dict(_FALLBACK_REPOSITORY))

    remote = _build_remote(mcp_url, transport)
    if remote is not None:
        card["remotes"] = [remote]

    return card


def _build_remote(base_url: str | None, transport: str) -> dict[str, str] | None:
    """Describe the remote endpoint this server actually serves.

    Returns None when the base URL is unknown or the transport serves no
    HTTP endpoint, so the card stays silent rather than pointing a discovery
    client at a path that would 404.
    """
    if not base_url:
        return None

    endpoint = _TRANSPORT_ENDPOINTS.get(transport)
    if endpoint is None:
        return None

    remote_type, path = endpoint
    return {"type": remote_type, "url": f"{base_url}{path}"}


def _resolve_base_url(request: Request) -> str | None:
    """Derive this server's absolute base URL from the incoming request.

    Returns None when the host is unknown, so the card omits ``remotes``
    rather than advertising an endpoint a remote client cannot reach.
    """
    return str(request.base_url).rstrip("/") or None


def register_server_card_routes(mcp: FastMCP, transport: str = "streamable-http") -> None:
    """Register the unauthenticated Server Card routes on the HTTP app.

    Args:
        mcp: The FastMCP server to mount routes on.
        transport: The transport this server runs, so the card advertises the
            endpoint that exists. Both card paths answer identically.
    """

    async def _serve_card(request: Request) -> Response:
        card = build_server_card(mcp_url=_resolve_base_url(request), transport=transport)
        return JSONResponse(card, headers=dict(_CARD_HEADERS))

    @mcp.custom_route(SERVER_CARD_PATH, methods=["GET"], include_in_schema=False)
    async def server_card(request: Request) -> Response:
        return await _serve_card(request)

    @mcp.custom_route(SERVER_CARD_WELL_KNOWN_PATH, methods=["GET"], include_in_schema=False)
    async def server_card_well_known(request: Request) -> Response:
        return await _serve_card(request)
