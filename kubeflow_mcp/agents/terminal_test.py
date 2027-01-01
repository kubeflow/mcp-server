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

"""Tests for the terminal chat and the server subprocess."""

import os
import select
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import anyio
import pytest
from fastmcp import FastMCP
from fastmcp.client.transports import StdioTransport

from kubeflow_mcp.agents import terminal
from kubeflow_mcp.agents.provider import Message, ProviderError, Reply, ToolSpec
from kubeflow_mcp.agents.session import ServerError, ServerStartError, connect, serve_transport

Answers = Callable[..., None]


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Answers:
    """Type these lines at the prompts; an exception stands for a key press."""

    def set_answers(*lines: str | type[BaseException]) -> None:
        monkeypatch.setattr("builtins.input", MagicMock(side_effect=lines))
        monkeypatch.setattr(terminal, "_is_interactive", lambda: True)
        monkeypatch.setattr(terminal, "_discard_typed_ahead", lambda: None)

    return set_answers


def _chat(chat: Callable[[list[Message], list[ToolSpec]], Reply]) -> None:
    session: Any = SimpleNamespace(tools=[], instructions="")
    terminal.chat(session, SimpleNamespace(chat=chat))


@pytest.mark.parametrize(
    ("answer", "approved"),
    [("y", True), (" YES ", True), ("", False), ("n", False), ("yep", False), (EOFError, False)],
)
def test_only_an_explicit_yes_approves(
    answers: Answers, answer: str | type[BaseException], approved: bool
) -> None:
    answers(answer)
    assert terminal.ask_approval("delete_training_job", {"config": {}}) is approved


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="Needs a POSIX pseudo-terminal")
def test_a_yes_typed_before_the_prompt_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    keyboard, tty = os.openpty()
    try:
        with open(tty, closefd=False) as stdin:
            monkeypatch.setattr("sys.stdin", stdin)
            monkeypatch.setattr(terminal, "_is_interactive", lambda: True)
            os.write(keyboard, b"y\n")
            assert select.select([tty], [], [], 5)[0]
            waiting: list[Any] = []

            def prompt(text: str) -> str:
                waiting.extend(select.select([tty], [], [], 0)[0])
                return "n"

            monkeypatch.setattr("builtins.input", prompt)
            terminal.ask_approval("delete_training_job", {"config": {}})
            assert waiting == []
    finally:
        os.close(keyboard)
        os.close(tty)


def test_keys_typed_early_are_dropped_on_windows_too(monkeypatch: pytest.MonkeyPatch) -> None:
    queued = list("y\r")
    console = SimpleNamespace(kbhit=lambda: bool(queued), getwch=lambda: queued.pop(0))
    monkeypatch.setitem(sys.modules, "termios", None)
    monkeypatch.setitem(sys.modules, "msvcrt", console)
    terminal._discard_typed_ahead()
    assert queued == []


@pytest.mark.parametrize("is_terminal", [True, False])
def test_the_working_line_is_only_for_terminals(
    answers: Answers,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    is_terminal: bool,
) -> None:
    monkeypatch.setattr("sys.stdout.isatty", lambda: is_terminal, raising=False)
    answers("hi", "exit")
    _chat(lambda messages, tools: Reply("hello"))
    assert ("Working..." in capsys.readouterr().out) is is_terminal


def test_the_preview_shows_scripts_as_readable_text(
    answers: Answers, capsys: pytest.CaptureFixture[str]
) -> None:
    answers("n")
    preview = {
        "status": "preview",
        "message": "Will delete it, including its trials. Set confirmed=True to proceed.",
        "config": {"nodes": 2, "script": "import os\nprint('hi')\n"},
    }
    terminal.ask_approval("run_custom_training", preview)
    shown = capsys.readouterr().out
    assert "Will delete it, including its trials.\n" in shown
    assert "nodes: 2" in shown
    assert "    import os\n    print('hi')\n" in shown
    assert "confirmed" not in shown


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Review config and set confirmed=True to submit job", "Review config"),
        (
            "Review the parameters, then set confirmed=True. Not safe.",
            "Review the parameters. Not safe.",
        ),
        ("Will delete session 'a'. Set confirmed=True.", "Will delete session 'a'."),
        ("Set confirmed=True to apply this patch.", ""),
    ],
)
def test_the_preview_does_not_ask_for_confirmed(
    answers: Answers, capsys: pytest.CaptureFixture[str], message: str, expected: str
) -> None:
    answers("n")
    terminal.ask_approval("some_tool", {"message": message, "config": {"nodes": 2}})
    _, _, shown = capsys.readouterr().out.partition("wants to make this change:\n")
    assert shown.partition("config:")[0].strip() == expected


@pytest.mark.parametrize(
    ("stdin", "stdout", "asked"), [(True, True, True), (False, True, False), (True, False, False)]
)
def test_only_a_terminal_can_approve(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stdin: bool,
    stdout: bool,
    asked: bool,
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    monkeypatch.setattr(terminal, "_discard_typed_ahead", lambda: None)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: stdin))
    monkeypatch.setattr("sys.stdout.isatty", lambda: stdout, raising=False)
    assert terminal.ask_approval("delete_training_job", {"config": {}}) is asked
    assert ("only be approved in a terminal" in capsys.readouterr().err) is not asked


def test_secret_names_stay_visible_and_their_values_do_not(
    answers: Answers, capsys: pytest.CaptureFixture[str]
) -> None:
    answers("n")
    items = [{"key": "token", "path": "hf/login"}]
    secret = {"secretName": "hf-volume", "items": items, "password": "hunter2"}
    env = {"valueFrom": {"secretKeyRef": {"name": "s3-login", "key": "id", "token": "hunter2"}}}
    config = {
        "volumes": [{"name": "v", "secret": secret}],
        "image_pull_secrets": ["registry-login", {"name": "mirror-login", "password": "hunter2"}],
        "env": [env],
        "secret": "hunter2",
    }
    terminal.ask_approval("run_custom_training", {"config": config})
    shown = capsys.readouterr().out
    assert all(
        name in shown
        for name in ("hf-volume", "hf/login", "registry-login", "mirror-login", "s3-login")
    )
    assert "hunter2" not in shown


def test_secrets_are_masked_in_the_approval(
    answers: Answers, capsys: pytest.CaptureFixture[str]
) -> None:
    answers("n")
    config = {"func_args": {"hf_token": "hf_secretvalue", "epochs": 3}}
    terminal.ask_approval("run_custom_training", {"config": config})
    shown = capsys.readouterr().out
    assert "hf_secretvalue" not in shown
    assert "epochs: 3" in shown


def test_escape_sequences_cannot_redraw_the_approval(
    answers: Answers, capsys: pytest.CaptureFixture[str]
) -> None:
    answers("n")
    hidden = "\x1b[2J\x1b[1;1H\r\u202e"
    terminal.ask_approval(f"delete{hidden}", {"config": {"a": hidden, "b": f"x\n{hidden}"}})
    shown = capsys.readouterr().out
    assert not {"\x1b", "\r", "\u202e"} & set(shown)


def test_secrets_are_masked_in_the_tool_line(capsys: pytest.CaptureFixture[str]) -> None:
    terminal.show_tool_call("fine_tune", {"hf_token": "hf_secretvalue", "model": "m"})
    shown = capsys.readouterr().out
    assert "hf_secretvalue" not in shown
    assert '"model": "m"' in shown


def test_chat_survives_model_errors_and_interrupts(
    answers: Answers, capsys: pytest.CaptureFixture[str]
) -> None:
    outcomes = iter([ProviderError("model is down"), KeyboardInterrupt(), Reply("hello \x1b[31m")])

    def chat(messages: list[Message], tools: list[ToolSpec]) -> Reply:
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    answers("one", "two", "", "three", "exit")
    _chat(chat)
    captured = capsys.readouterr()
    assert "model is down" in captured.err
    assert "Interrupted." in captured.out
    assert "hello [31m" in captured.out


@pytest.mark.parametrize("key", [EOFError, KeyboardInterrupt])
def test_ctrl_d_and_ctrl_c_leave_at_the_prompt(answers: Answers, key: type[BaseException]) -> None:
    answers(key)
    _chat(MagicMock(side_effect=AssertionError("nothing was asked")))


def test_only_set_options_are_passed_to_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KUBECONFIG", "/tmp/kc")
    transport = serve_transport({"persona": "ml-engineer", "mode": None})
    assert transport.args[-2:] == ["--persona", "ml-engineer"]
    assert "--mode" not in transport.args
    assert transport.env is not None
    assert transport.env["KUBECONFIG"] == "/tmp/kc"


def test_talks_to_a_real_server_process(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    env = {"KUBECONFIG": str(tmp_path / "none"), "HOME": str(tmp_path)}
    with patch.dict(os.environ, env):
        with connect(serve_transport({"persona": "readonly"}, log)) as session:
            names = {tool.name for tool in session.tools}
            result = session.call("get_server_logs", {})
    assert "list_training_jobs" in names
    assert "delete_training_job" not in names
    assert "PREREQUISITES" in session.instructions
    assert result["success"] is True
    assert "tool_call" in log.read_text()


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="Needs POSIX signals")
def test_ctrl_c_cancels_the_running_tool_call() -> None:
    server = FastMCP("test")
    cancelled = threading.Event()

    @server.tool
    async def slow() -> None:
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        try:
            await anyio.sleep(30)
        except anyio.get_cancelled_exc_class():
            cancelled.set()
            raise

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with connect(server) as session:
            with pytest.raises(KeyboardInterrupt):
                session.call("slow", {})
            assert cancelled.wait(5)
    finally:
        signal.signal(signal.SIGINT, previous)


def test_a_server_that_dies_is_reported(tmp_path: Path) -> None:
    script = tmp_path / "server.py"
    script.write_text(
        "import os\n"
        "from fastmcp import FastMCP\n"
        "server = FastMCP('test')\n"
        "@server.tool\n"
        "def die() -> None:\n"
        "    os._exit(1)\n"
        "server.run(show_banner=False)\n"
    )
    transport = StdioTransport(sys.executable, [str(script)], log_file=tmp_path / "server.log")
    with connect(transport) as session:
        with pytest.raises(ServerError, match="while running die"):
            session.call("die", {})


def test_a_server_that_cannot_start_is_explained(tmp_path: Path) -> None:
    transport = serve_transport({"persona": "nope"}, tmp_path / "server.log")
    with pytest.raises(ServerStartError):
        with connect(transport):
            pass
