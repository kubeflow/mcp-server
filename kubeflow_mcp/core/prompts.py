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

"""MCP prompts loaded dynamically from client modules.

A client module may export ``CLIENT_PROMPTS``, a list of :class:`ClientPrompt`.
Each prompt is a user-invoked entry point (a slash command in most MCP clients)
into one of the client's guided workflows. Prompts complement the server
instructions and Agent Skills: those are loaded by the agent, a prompt is
chosen by the user and filled in with arguments.

A prompt is registered only when every tool it drives survives the persona,
policy and ``read_only`` filters, so a client never offers a workflow it cannot
run. Arguments may complete from a list tool's live response; completion calls
the tool through the same wrapper as a ``tools/call`` (rate limit, circuit
breaker, audit log, namespace policy).
"""

import asyncio
import logging
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastmcp.exceptions import NotFoundError, PromptError, ResourceError
from fastmcp.prompts import Message, Prompt, PromptArgument
from mcp.types import (
    CompletionArgument,
    CompletionContext,
    EmbeddedResource,
    PromptReference,
    ResourceTemplateReference,
    TextResourceContents,
)
from pydantic import PrivateAttr

if TYPE_CHECKING:
    from fastmcp import FastMCP

logger = logging.getLogger(__name__)

# Clients request completions as the user types, so one list call is reused for
# the following keystrokes instead of reaching the cluster (and the rate limiter)
# on every one of them. Only successful lists are cached, and a refused list drops
# the tool's cached names, so a permission change is honoured on the next miss and
# never outlives the TTL.
COMPLETION_CACHE_TTL_SECONDS = 5.0


@dataclass(frozen=True)
class CompletionSource:
    """Completion candidates read from a list tool's response.

    The candidates are ``response["data"][items][*][field]``. ``context`` names
    prompt arguments that are forwarded to the tool when the user has already
    filled them in (e.g. ``namespace``).
    """

    tool: str
    items: str
    field: str = "name"
    context: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromptArg:
    """A prompt argument.

    ``default`` is the text rendered in place of an optional argument the user
    left empty.
    """

    name: str
    description: str
    required: bool = False
    default: str = ""
    complete: CompletionSource | None = None


@dataclass(frozen=True)
class ClientPrompt:
    """A guided workflow exposed as an MCP prompt.

    ``template`` is formatted with the arguments (``str.format`` fields).
    ``tools`` lists every tool the workflow calls: the prompt is offered only
    when all of them are allowed. ``resources`` are URIs of this client's
    ``CLIENT_RESOURCES`` whose content is embedded after the steps.
    """

    name: str
    title: str
    description: str
    template: str
    tools: tuple[str, ...]
    arguments: tuple[PromptArg, ...] = ()
    resources: tuple[str, ...] = ()

    def argument(self, name: str) -> PromptArg | None:
        return next((arg for arg in self.arguments if arg.name == name), None)


class _ClientPromptComponent(Prompt):
    """FastMCP prompt that renders a :class:`ClientPrompt`."""

    _spec: ClientPrompt = PrivateAttr()
    _server: "FastMCP" = PrivateAttr()
    _suffix: str = PrivateAttr(default="")

    @classmethod
    def build(cls, spec: ClientPrompt, server: "FastMCP", suffix: str) -> "_ClientPromptComponent":
        component = cls(
            name=spec.name,
            title=spec.title,
            description=spec.description,
            arguments=[
                PromptArgument(name=arg.name, description=arg.description, required=arg.required)
                for arg in spec.arguments
            ],
        )
        component._spec = spec
        component._server = server
        component._suffix = suffix.strip()
        return component

    async def render(self, arguments: dict[str, Any] | None = None) -> list[Message | str]:
        spec = self._spec
        supplied = {key: value for key, value in (arguments or {}).items() if value}
        missing = [arg.name for arg in spec.arguments if arg.required and arg.name not in supplied]
        if missing:
            raise PromptError(f"Missing required arguments: {', '.join(missing)}")

        values = {arg.name: supplied.get(arg.name, arg.default) for arg in spec.arguments}
        text = spec.template.format_map(values)
        if self._suffix:
            text = f"{text}\n\n{self._suffix}"

        messages: list[Message | str] = [text]
        for uri in spec.resources:
            try:
                result = await self._server.read_resource(uri, run_middleware=False)
            except (NotFoundError, ResourceError):
                # The steps still stand on their own; readiness already reports the gap.
                logger.warning(f"Prompt {spec.name}: resource {uri} unavailable, not embedded")
                continue
            for content in result.contents:
                if isinstance(content.content, str):
                    resource = TextResourceContents(
                        uri=uri,
                        mime_type=content.mime_type or "text/markdown",
                        text=content.content,
                    )
                    messages.append(Message(EmbeddedResource(type="resource", resource=resource)))
        return messages


class _Completer:
    """Answers ``completion/complete`` for the prompts registered on one server."""

    def __init__(
        self,
        prompts: Mapping[str, ClientPrompt],
        call_tool: Callable[..., Any],
        ttl: float = COMPLETION_CACHE_TTL_SECONDS,
    ) -> None:
        self._prompts = prompts
        self._call_tool = call_tool
        self._ttl = ttl
        self._cache: dict[tuple[Any, ...], tuple[float, list[str]]] = {}

    async def __call__(
        self,
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        context: CompletionContext | None,
    ) -> list[str] | None:
        if not isinstance(ref, PromptReference):
            return None
        spec = self._prompts.get(ref.name)
        arg = spec.argument(argument.name) if spec else None
        if arg is None or arg.complete is None:
            return None

        typed = (context.arguments if context else None) or {}
        kwargs = {name: typed[name] for name in arg.complete.context if typed.get(name)}
        candidates = await self._candidates(arg.complete, kwargs)
        return [value for value in candidates if value.startswith(argument.value)]

    async def _candidates(self, source: CompletionSource, kwargs: dict[str, str]) -> list[str]:
        key = (source.tool, source.items, source.field, *sorted(kwargs.items()))
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and cached[0] > now:
            return cached[1]

        values = await asyncio.to_thread(self._fetch, source, kwargs)
        self._cache = {k: v for k, v in self._cache.items() if v[0] > now}
        if values is None:
            # A refused or failed list may mean access was revoked: stop suggesting names
            # this tool returned earlier, and retry live on the next keystroke.
            self._cache = {k: v for k, v in self._cache.items() if k[0] != source.tool}
            return []
        self._cache[key] = (now + self._ttl, values)
        return values

    def _fetch(self, source: CompletionSource, kwargs: dict[str, str]) -> list[str] | None:
        """Return the candidate names, or None when the list call failed or was refused."""
        try:
            result = self._call_tool(source.tool, **kwargs)
        except Exception:
            logger.debug("completion_source_failed", extra={"tool": source.tool}, exc_info=True)
            return None
        if not isinstance(result, dict) or "error" in result:
            return None
        items = (result.get("data") or {}).get(source.items) or []
        return [
            item[source.field]
            for item in items
            if isinstance(item, dict) and isinstance(item.get(source.field), str)
        ]


def register_prompts(
    mcp: "FastMCP",
    loaded_modules: Mapping[str, Any],
    allowed_tools: Collection[str],
    call_tool: Callable[..., Any],
    suffix: str = "",
) -> int:
    """Register client prompts whose tools are all allowed, plus their completions.

    Args:
        mcp: Server to register on.
        loaded_modules: Client modules; each may export ``CLIENT_PROMPTS``.
        allowed_tools: Tools left after the persona, policy and read_only filters.
        call_tool: ``call_tool(name, **kwargs)`` runs a tool for completion.
        suffix: Text appended to every rendered prompt (tool access in dynamic modes).

    Returns:
        Number of prompts registered.

    Raises:
        ValueError: If two prompts share a name, or a completion source is not
            one of its prompt's tools (both are programming errors).
    """
    allowed = set(allowed_tools)
    registered: dict[str, ClientPrompt] = {}

    for module in loaded_modules.values():
        for spec in getattr(module, "CLIENT_PROMPTS", []):
            if spec.name in registered:
                raise ValueError(f"Duplicate MCP prompt name '{spec.name}'")
            for arg in spec.arguments:
                if arg.complete and arg.complete.tool not in spec.tools:
                    raise ValueError(
                        f"Prompt '{spec.name}' completes '{arg.name}' from "
                        f"'{arg.complete.tool}', which is not one of its tools"
                    )
            denied = sorted(set(spec.tools) - allowed)
            if denied:
                logger.debug(f"Skipped prompt {spec.name}: tools not allowed {denied}")
                continue
            mcp.add_prompt(_ClientPromptComponent.build(spec, mcp, suffix))
            registered[spec.name] = spec
            logger.debug(f"Registered prompt: {spec.name}")

    if any(arg.complete for spec in registered.values() for arg in spec.arguments):
        mcp.add_completion_handler(_Completer(registered, call_tool))

    logger.info(f"Registered {len(registered)} MCP prompts")
    return len(registered)
