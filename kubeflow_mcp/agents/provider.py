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

"""The interface between the agent and a language model."""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ToolSpec:
    """A tool as the model sees it."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """A tool call the model asked for."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Message:
    """One entry in the conversation. ``tool_name`` is set on tool results only."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None


@dataclass(frozen=True)
class Reply:
    """What the model answered: text, tool calls, or both."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: str = ""


class ProviderError(Exception):
    """The model could not answer. The message is shown to the user as is."""


class ContextOverflowError(ProviderError):
    """The conversation is longer than the model's context window."""


class AgentProvider(Protocol):
    """A language model backend.

    The agent keeps the conversation and runs the tools, so a provider only turns
    messages into one reply and raises ``ProviderError`` when it cannot. A conversation
    that is too long must raise ``ContextOverflowError`` rather than be cut silently.
    """

    def chat(self, messages: list[Message], tools: list[ToolSpec]) -> Reply:
        """Return the model's next reply."""
        ...
