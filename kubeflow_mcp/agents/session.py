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

"""Synchronous connection to a kubeflow-mcp server."""

import json
import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from fastmcp.client.transports import StdioTransport
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, Tool


def serve_transport(options: dict[str, str | None], log_file: Path | None = None) -> StdioTransport:
    """Launch ``kubeflow-mcp serve`` as a subprocess, passing only the options that are set.

    The server resolves the rest from its env vars and config file, as it does for any
    other client.
    """
    args = ["-m", "kubeflow_mcp", "serve", "--transport", "stdio", "--no-banner"]
    for name, value in options.items():
        if value is not None:
            args += [f"--{name}", value]
    # The MCP client passes on only a few variables by default, which would drop
    # KUBECONFIG and the KUBEFLOW_MCP_* settings.
    env = {"FASTMCP_LOG_LEVEL": "WARNING", **os.environ}
    return StdioTransport(sys.executable, args, env=env, log_file=log_file)


class ServerError(Exception):
    """The server went away. The message is shown to the user as is."""


class ServerStartError(ServerError):
    """The server did not start."""


class ServerSession:
    """The tools of a connected server, callable from ordinary code.

    MCP traffic runs in a background event loop. The conversation stays on the main
    thread, where Ctrl-C interrupts a prompt, the model or a tool call straight away.
    """

    def __init__(self, portal: BlockingPortal, client: Client) -> None:
        self._portal = portal
        self._client = client
        self.instructions: str = client.instructions or ""
        self.tools: list[Tool] = portal.call(client.list_tools)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool and return its response. Protocol errors come back as ``error``."""

        async def call_tool() -> CallToolResult:
            return await self._client.call_tool(name, arguments, raise_on_error=False)

        future = self._portal.start_task_soon(call_tool)
        try:
            result = future.result()
        except KeyboardInterrupt:
            future.cancel()
            raise
        except MCPError as e:
            if e.error.code != CONNECTION_CLOSED:
                return {"error": str(e)}
            raise ServerError(
                f"Lost the connection to the server while running {name}. "
                "Check whether it took effect before trying again."
            ) from e
        if not result.is_error and isinstance(result.structured_content, dict):
            return result.structured_content
        text = "\n".join(block.text for block in result.content if hasattr(block, "text"))
        if result.is_error:
            return {"error": text}
        try:
            parsed = json.loads(text)
        except ValueError:
            return {"result": text}
        return parsed if isinstance(parsed, dict) else {"result": parsed}


@contextmanager
def connect(server: Any) -> Iterator[ServerSession]:
    """Connect to a server: a transport, or a FastMCP instance in tests."""
    with start_blocking_portal() as portal, ExitStack() as stack:
        client = Client(server)
        try:
            stack.enter_context(portal.wrap_async_context_manager(client))
            session = ServerSession(portal, client)
        except MCPError as e:
            raise ServerStartError("The server did not start.") from e
        yield session
