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

"""Interactive terminal chat."""

import json
from typing import Any

import click
import yaml

from kubeflow_mcp.agents.agent import Agent
from kubeflow_mcp.agents.provider import AgentProvider, ProviderError
from kubeflow_mcp.agents.session import ServerSession
from kubeflow_mcp.core.security import mask_sensitive_data

EXIT_COMMANDS = frozenset({"exit", "quit"})
# Parts of a preview that tell the model what to do rather than what would change.
_PREVIEW_ENVELOPE = frozenset({"success", "status", "message", "_meta"})


class _BlockDumper(yaml.SafeDumper):
    """Writes multi-line text, such as a training script, as a readable block."""


def _represent_text(dumper: yaml.SafeDumper, text: str) -> yaml.ScalarNode:
    style = "|" if "\n" in text else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", text, style=style)


_BlockDumper.add_representer(str, _represent_text)


def printable(text: str) -> str:
    """Drop control characters from text the model or the cluster produced.

    Pod logs can carry terminal escape sequences, which could redraw the screen and
    disguise what the user is asked to approve.
    """
    return "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")


def show_tool_call(name: str, arguments: dict[str, Any]) -> None:
    """Print the call that is about to run, with secrets masked."""
    shown = json.dumps(mask_sensitive_data(arguments), default=str)
    click.secho(printable(f"  {name} {shown}"), dim=True)


def show_thinking(text: str) -> None:
    """Print the model's reasoning."""
    click.secho(printable(text.strip()), dim=True, italic=True)


def ask_approval(name: str, preview: dict[str, Any]) -> bool:
    """Show a preview and ask the user. Anything other than yes declines."""
    details = {key: value for key, value in preview.items() if key not in _PREVIEW_ENVELOPE}
    click.secho(printable(f"\n{name} wants to make this change:"), fg="yellow", bold=True)
    click.echo(
        printable(yaml.dump(details, Dumper=_BlockDumper, sort_keys=False, allow_unicode=True))
    )
    try:
        answer = input("Run it? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def chat(session: ServerSession, provider: AgentProvider) -> None:
    """Talk to the agent until the user leaves."""
    agent = Agent(session, provider, ask_approval, show_tool_call, show_thinking)
    click.echo(f"Connected: {len(session.tools)} tools. Type 'exit' to leave.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            click.echo()
            return
        if text.lower() in EXIT_COMMANDS:
            return
        if not text:
            continue
        try:
            click.echo(f"\n{printable(agent.run(text))}")
        except ProviderError as e:
            click.secho(printable(str(e)), fg="red", err=True)
        except KeyboardInterrupt:
            click.echo("\nInterrupted.")
