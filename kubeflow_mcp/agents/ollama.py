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

"""Ollama provider, using the ``/api/chat`` endpoint."""

import os
from ipaddress import ip_address
from typing import Any, TypeVar

import httpx2

from kubeflow_mcp.agents.provider import (
    ContextOverflowError,
    Message,
    ProviderError,
    Reply,
    ToolCall,
    ToolSpec,
)

DEFAULT_PORT = 11434
DEFAULT_HOST = f"http://127.0.0.1:{DEFAULT_PORT}"
CONNECT_TIMEOUT = 5.0
# A local model can take minutes to load and answer, so only the connection is short.
CHAT_TIMEOUT = 600.0

T = TypeVar("T", str, list, dict)


def _base_url(host: str) -> str:
    """Accept the forms OLLAMA_HOST allows, such as ``host:port`` without a scheme."""
    host = host.strip().rstrip("/") or DEFAULT_HOST
    if "://" not in host:
        url = httpx2.URL(f"http://{host}")
        # As in Ollama itself, a bare host means its own port rather than port 80.
        host = str(url if url.port else url.copy_with(port=DEFAULT_PORT)).rstrip("/")
    # 0.0.0.0 is an address to listen on; clients reach that server over loopback.
    return host.replace("://0.0.0.0", "://127.0.0.1")


def _is_loopback(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _to_wire(message: Message) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in message.tool_calls
        ]
    if message.tool_name:
        wire["tool_name"] = message.tool_name
    return wire


def _field(data: Any, key: str, kind: type[T]) -> T:
    """Read a field of Ollama's answer, which is empty if the field is missing."""
    value = (data.get(key) or kind()) if isinstance(data, dict) else None
    if not isinstance(value, kind):
        raise ProviderError(f"Ollama sent an unreadable answer (unexpected '{key}').")
    return value


class OllamaProvider:
    """Chat with a model served by Ollama."""

    def __init__(
        self,
        model: str,
        *,
        thinking: bool = False,
        num_ctx: int = 16384,
        host: str | None = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._thinking = thinking
        self._num_ctx = num_ctx
        host = host or os.environ.get("OLLAMA_HOST", "")
        try:
            url = httpx2.URL(_base_url(host))
            is_local = _is_loopback(url.host)
            self._http = httpx2.Client(
                base_url=url,
                timeout=httpx2.Timeout(CHAT_TIMEOUT, connect=CONNECT_TIMEOUT),
                transport=transport,
                # Proxy settings would otherwise send a chat with a local model off the
                # machine. SSL_CERT_FILE is read here, since trust_env covers that as well.
                trust_env=not is_local,
                verify=httpx2.create_ssl_context() if is_local else True,
            )
            # For messages, so without a user name or password.
            self.address = str(url.copy_with(userinfo=b""))
        except httpx2.InvalidURL as e:
            # The address is not repeated, because it can contain a password.
            raise ProviderError(
                "OLLAMA_HOST is not a valid address. Use host:port, or a URL such as "
                "https://gpu-box:11434."
            ) from e
        except ImportError as e:  # A SOCKS proxy without the package it needs
            raise ProviderError(f"Cannot use the configured proxy: {e}") from e

    def close(self) -> None:
        """Close the HTTP connection."""
        self._http.close()

    def chat(self, messages: list[Message], tools: list[ToolSpec]) -> Reply:
        """Return the model's next reply."""
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [_to_wire(message) for message in messages],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ],
            "stream": False,
            # The default window can be smaller than the tool definitions.
            "options": {"num_ctx": self._num_ctx},
            # Otherwise Ollama cuts a long conversation without an error, and the user's
            # question can be part of what it drops.
            "truncate": False,
            # Always sent, because Ollama turns thinking on by default for models that have it.
            "think": self._thinking,
        }
        try:
            response = self._http.post("/api/chat", json=body)
        except httpx2.ConnectError as e:
            raise ProviderError(
                f"Cannot reach Ollama at {self.address}. Start it with 'ollama serve', "
                "or set OLLAMA_HOST."
            ) from e
        except httpx2.HTTPError as e:
            raise ProviderError(f"Ollama request failed: {e or type(e).__name__}") from e
        return self._parse(response)

    def _parse(self, response: httpx2.Response) -> Reply:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            raise ProviderError(f"Ollama sent an unreadable answer (HTTP {response.status_code}).")
        if response.status_code == 404:
            raise ProviderError(
                f"Ollama has no model '{self._model}'. Run 'ollama pull {self._model}'."
            )
        if response.status_code != 200:
            error = str(payload.get("error") or f"HTTP {response.status_code}")
            if response.status_code == 400 and "context" in error:
                raise ContextOverflowError(f"Ollama: {error}")
            raise ProviderError(f"Ollama: {error}")

        message = _field(payload, "message", dict)
        calls = [_field(call, "function", dict) for call in _field(message, "tool_calls", list)]
        return Reply(
            content=_field(message, "content", str),
            tool_calls=[
                # The agent checks the arguments, and tells the model if they are not an object.
                ToolCall(name=_field(call, "name", str), arguments=call.get("arguments") or {})
                for call in calls
            ],
            # Some models think even when told not to.
            thinking=_field(message, "thinking", str) if self._thinking else "",
        )
