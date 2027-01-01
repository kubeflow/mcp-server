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
import re
import sys
from typing import Any

import click
import yaml

from kubeflow_mcp.agents.agent import Agent
from kubeflow_mcp.agents.provider import AgentProvider, Message, ProviderError, Reply, ToolSpec
from kubeflow_mcp.agents.session import ServerSession
from kubeflow_mcp.core.security import mask_sensitive_data

EXIT_COMMANDS = frozenset({"exit", "quit"})
# Parts of a preview that say nothing about what would change.
_PREVIEW_ENVELOPE = frozenset({"success", "status", "_meta"})
# How previews tell an MCP client to go on. Here the user answers a prompt instead.
# It is a sentence of its own at the end, or the last part of one: "Review it and set ...".
_CONFIRM_SENTENCE = re.compile(
    r",?\s+(and|then) set confirmed=True[^.]*|\s*\bset confirmed=True[^.]*\.?$", re.IGNORECASE
)


# Kubernetes fields that point to a Secret, and the parts that only name it.
_SECRET_REFERENCES = {
    "secret": ("secretName", "items", "optional"),
    "secretRef": ("name", "optional"),
    "secretKeyRef": ("name", "key", "optional"),
}
_PULL_SECRETS = frozenset({"image_pull_secrets", "imagePullSecrets"})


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


def _masked(data: dict[str, Any]) -> dict[str, Any]:
    """Mask credentials, but keep the names of the Secrets a change would use."""
    result = mask_sensitive_data(data)
    for key, value in data.items():
        if key in _PULL_SECRETS and isinstance(value, list):
            result[key] = [item.get("name") if isinstance(item, dict) else item for item in value]
        elif key in _SECRET_REFERENCES and isinstance(value, dict):
            names = {part: value[part] for part in _SECRET_REFERENCES[key] if part in value}
            result[key] = names or "***"
        elif isinstance(value, dict) and isinstance(result[key], dict):
            result[key] = _masked(value)
        elif isinstance(value, list) and isinstance(result[key], list):
            result[key] = [
                _masked(item) if isinstance(item, dict) else shown
                for item, shown in zip(value, result[key], strict=True)
            ]
    return result


def show_tool_call(name: str, arguments: dict[str, Any]) -> None:
    """Print the call that is about to run, with secrets masked."""
    shown = json.dumps(_masked(arguments), default=str)
    click.secho(printable(f"  {name} {shown}"), dim=True)


def show_thinking(text: str) -> None:
    """Print the model's reasoning."""
    click.secho(printable(text.strip()), dim=True, italic=True)


def show_forgotten() -> None:
    """Say that the model no longer remembers the start of the chat."""
    click.secho("  (The chat got too long, so the oldest questions were forgotten.)", dim=True)


class _WithStatus:
    """Shows that the model is working, since a local one can be silent for minutes."""

    def __init__(self, provider: AgentProvider) -> None:
        self._provider = provider

    def chat(self, messages: list[Message], tools: list[ToolSpec]) -> Reply:
        if not sys.stdout.isatty():
            return self._provider.chat(messages, tools)
        click.secho("  Working... (Ctrl-C to stop)", dim=True, nl=False)
        try:
            return self._provider.chat(messages, tools)
        finally:
            click.echo("\r\033[K", nl=False)


def _is_interactive() -> bool:
    """Report whether the user both sees the preview and types the answer in a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _discard_typed_ahead() -> None:
    """Drop keys typed before a prompt appeared, so they cannot answer it."""
    try:
        import termios
    except ImportError:  # Windows
        import msvcrt

        while msvcrt.kbhit():  # type: ignore[attr-defined]
            msvcrt.getwch()  # type: ignore[attr-defined]
        return
    termios.tcflush(sys.stdin, termios.TCIFLUSH)


def ask_approval(name: str, preview: dict[str, Any]) -> bool:
    """Show a preview and ask the user. Anything other than yes declines."""
    details = _masked(
        {key: value for key, value in preview.items() if key not in _PREVIEW_ENVELOPE}
    )
    message = _CONFIRM_SENTENCE.sub("", str(details.pop("message", "")))
    click.secho(printable(f"\n{name} wants to make this change:"), fg="yellow", bold=True)
    if message:
        click.echo(printable(message))
    click.echo(
        printable(yaml.dump(details, Dumper=_BlockDumper, sort_keys=False, allow_unicode=True))
    )
    if not _is_interactive():
        # A piped answer was written before anyone could read this preview, and with the
        # output redirected the user may not see it at all.
        click.secho(
            "Not run: a change can only be approved in a terminal, without redirection.",
            fg="yellow",
            err=True,
        )
        return False
    _discard_typed_ahead()
    try:
        answer = input("Run it? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def chat(session: ServerSession, provider: AgentProvider) -> None:
    """Talk to the agent until the user leaves."""
    agent = Agent(
        session,
        _WithStatus(provider),
        approve=ask_approval,
        on_tool_call=show_tool_call,
        on_thinking=show_thinking,
        on_forget=show_forgotten,
    )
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
