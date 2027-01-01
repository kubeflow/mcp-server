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

"""Tests for the agent loop against real FastMCP servers and a scripted model."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from fastmcp import FastMCP

from kubeflow_mcp.agents.agent import (
    EMPTY_REPLY,
    MAX_STEPS,
    Agent,
    _model_view,
    _with_confirmed,
    _with_full_text,
)
from kubeflow_mcp.agents.provider import (
    ContextOverflowError,
    Message,
    ProviderError,
    Reply,
    ToolCall,
    ToolSpec,
)
from kubeflow_mcp.agents.session import ServerSession, connect
from kubeflow_mcp.core import dynamic_tools
from kubeflow_mcp.core.server import CLIENT_MODULES, create_server


class ScriptedModel:
    """Plays back replies and records what it was shown."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.tools: list[ToolSpec] = []

    def chat(self, messages: list[Message], tools: list[ToolSpec]) -> Reply:
        self.tools = tools
        return self.replies.pop(0)


class Cluster:
    """Stands in for a mutating tool's backend."""

    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_job(self, name: str, confirmed: bool = False) -> dict[str, Any]:
        if not confirmed:
            return {"success": True, "status": "preview", "config": {"job": name}}
        self.deleted.append(name)
        return {"success": True, "data": {"deleted": name}}


@pytest.fixture
def cluster() -> Cluster:
    return Cluster()


@pytest.fixture(params=["full", "progressive", "semantic"])
def session(request: pytest.FixtureRequest, cluster: Cluster) -> Iterator[ServerSession]:
    """The same mutating tool, registered directly or behind execute_tool."""

    def delete_job(name: str, confirmed: bool = False) -> dict[str, Any]:
        return cluster.delete_job(name, confirmed)

    server = FastMCP("test", instructions="SERVER GUIDANCE")
    with (
        patch.dict(dynamic_tools.TOOL_REGISTRY, clear=True),
        patch.dict(dynamic_tools.TOOL_HIERARCHY, clear=True),
    ):
        if request.param == "full":
            server.tool()(delete_job)
        else:
            dynamic_tools.init_dynamic_tools([delete_job], {})
            for tool in dynamic_tools.get_mode_tools(request.param):
                server.tool()(tool)
        with connect(server) as connected:
            yield connected


def _is_dynamic(session: ServerSession) -> bool:
    return "execute_tool" in {tool.name for tool in session.tools}


def _delete(session: ServerSession, **extra: Any) -> ToolCall:
    arguments = {"name": "job-a", **extra}
    if not _is_dynamic(session):
        return ToolCall("delete_job", arguments)
    return ToolCall("execute_tool", {"tool_name": "delete_job", "arguments": arguments})


def test_answers_without_tools(session: ServerSession) -> None:
    agent = Agent(session, ScriptedModel(Reply("hello")), approve=lambda *_: False)
    assert agent.run("hi") == "hello"
    assert "SERVER GUIDANCE" in agent.messages[0].content


@pytest.mark.parametrize("approved", [True, False])
def test_a_change_runs_only_after_approval(
    session: ServerSession, cluster: Cluster, approved: bool
) -> None:
    asked: list[tuple[str, dict[str, Any]]] = []

    def approve(name: str, preview: dict[str, Any]) -> bool:
        assert cluster.deleted == []
        asked.append((name, preview["config"]))
        return approved

    agent = Agent(
        session, ScriptedModel(Reply("", [_delete(session)]), Reply("done")), approve=approve
    )
    assert agent.run("delete job-a") == "done"
    assert asked == [("delete_job", {"job": "job-a"})]
    assert cluster.deleted == (["job-a"] if approved else [])
    assert ("declined" in agent.messages[-2].content) is not approved


@pytest.mark.parametrize("value", [True, "true", 1])
def test_the_model_cannot_confirm_for_the_user(
    session: ServerSession, cluster: Cluster, value: Any
) -> None:
    asked: list[str] = []

    def decline(name: str, preview: dict[str, Any]) -> bool:
        asked.append(name)
        return False

    model = ScriptedModel(Reply("", [_delete(session, confirmed=value)]), Reply("ok"))
    Agent(session, model, approve=decline).run("delete job-a")
    assert asked == ["delete_job"]
    assert cluster.deleted == []


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("execute_tool", {"tool_name": "delete_job", "arguments": '{"confirmed": true}'}),
        ToolCall("delete_job", '{"name": "job-a", "confirmed": true}'),  # type: ignore[arg-type]
    ],
)
def test_arguments_that_are_not_objects_never_reach_the_server(
    session: ServerSession, cluster: Cluster, call: ToolCall
) -> None:
    agent = Agent(session, ScriptedModel(Reply("", [call]), Reply("ok")), approve=lambda *_: True)
    with patch.object(session, "call") as server_call:
        agent.run("delete job-a")
    server_call.assert_not_called()
    assert "must be a JSON object" in agent.messages[-2].content


def test_execute_tool_cannot_be_nested_to_smuggle_in_an_approval() -> None:
    server = create_server(
        clients=list(CLIENT_MODULES), persona="platform-admin", mode="progressive"
    )
    inner = {"tool_name": "delete_training_job", "arguments": {"name": "a", "confirmed": True}}
    call = ToolCall("execute_tool", {"tool_name": "execute_tool", "arguments": inner})
    with connect(server) as real:
        agent = Agent(real, ScriptedModel(Reply("", [call]), Reply("ok")), lambda *_: True)
        agent.run("delete a")
    assert "Tool 'execute_tool' not found" in agent.messages[-2].content


def test_execute_tool_without_arguments_sends_an_empty_object() -> None:
    call = ToolCall("execute_tool", {"tool_name": "list_runtimes"})
    assert _with_confirmed(call, False) == {"tool_name": "list_runtimes", "arguments": {}}


def test_confirmed_is_never_listed_as_required() -> None:
    schema = {"properties": {"name": {}, "confirmed": {}}, "required": ["name", "confirmed"]}
    assert _model_view(schema) == {"properties": {"name": {}}, "required": ["name"]}


def test_the_whole_script_is_shown_for_approval() -> None:
    script = "print('ok')\n" * 30 + "print('the end')\n"
    seen: list[dict[str, Any]] = []

    def decline(name: str, preview: dict[str, Any]) -> bool:
        seen.append(preview["config"])
        return False

    call = ToolCall("run_custom_training", {"script": script, "runtime": "torch-distributed"})
    server = create_server(clients=["trainer"], persona="ml-engineer")
    workspace = "kubeflow_mcp.trainer.api.training._ensure_workspace"
    with patch(workspace, return_value=(None, None)), connect(server) as real:
        agent = Agent(real, ScriptedModel(Reply("", [call]), Reply("ok")), decline)
        agent.run("train")
    assert seen and seen[0]["script"] == script, agent.messages[-2].content


def test_only_a_shortened_value_is_replaced() -> None:
    preview = {"status": "preview", "config": {"script": "abc...", "image": "x...", "nodes": 2}}
    arguments = {"script": "abcdef", "image": "something else", "nodes": 3}
    config = {"script": "abcdef", "image": "x...", "nodes": 2}
    assert _with_full_text(preview, arguments)["config"] == config


def test_approval_does_not_carry_over_to_the_next_call(
    session: ServerSession, cluster: Cluster
) -> None:
    answers = iter([True, False])
    model = ScriptedModel(Reply("", [_delete(session), _delete(session)]), Reply("ok"))
    Agent(session, model, approve=lambda *_: next(answers)).run("delete it twice")
    assert cluster.deleted == ["job-a"]


def test_tool_errors_go_back_to_the_model(session: ServerSession) -> None:
    model = ScriptedModel(Reply("", [ToolCall("missing", {})]), Reply("sorry"))
    agent = Agent(session, model, approve=lambda *_: False)
    assert agent.run("hi") == "sorry"
    assert "Unknown tool" in agent.messages[-2].content


def test_an_empty_reply_gets_one_hint_and_another_try(session: ServerSession) -> None:
    calls = Reply("", [ToolCall("missing", {})])
    model = ScriptedModel(Reply(""), calls, Reply(" \n"), Reply("done"))
    agent = Agent(session, model, approve=lambda *_: False)
    assert agent.run("hi") == "done"
    hints = [m.content for m in agent.messages if m.content.startswith("Your reply was empty")]
    assert len(hints) == 2
    assert session.tools[0].name in hints[0]
    assert ("through execute_tool" in hints[0]) is _is_dynamic(session)


def test_a_model_that_stays_empty_is_explained(session: ServerSession) -> None:
    model = ScriptedModel(Reply(""), Reply(""), Reply("too late"))
    assert Agent(session, model, approve=lambda *_: False).run("hi") == EMPTY_REPLY


class SmallWindow:
    """Answers with the questions it can still see, up to a number of messages."""

    def __init__(self, limit: int) -> None:
        self.limit = limit

    def chat(self, messages: list[Message], tools: list[ToolSpec]) -> Reply:
        if len(messages) > self.limit:
            raise ContextOverflowError("too long")
        assert messages[0].role == "system"
        return Reply(" ".join(m.content for m in messages if m.role == "user"))


def test_a_long_chat_forgets_its_oldest_questions_and_says_so(session: ServerSession) -> None:
    forgotten: list[bool] = []
    agent = Agent(
        session, SmallWindow(4), lambda *_: False, on_forget=lambda: forgotten.append(True)
    )
    assert [agent.run(q) for q in ("one", "two", "three")] == ["one", "one two", "two three"]
    assert forgotten == [True]
    assert agent.run("four") == "three four"


def test_forgetting_is_reported_even_when_the_next_attempt_fails(session: ServerSession) -> None:
    forgotten: list[bool] = []
    provider = Mock(side_effect=[Reply("a"), ContextOverflowError("long"), ProviderError("down")])
    agent = Agent(
        session,
        SimpleNamespace(chat=provider),
        lambda *_: False,
        on_forget=lambda: forgotten.append(True),
    )
    agent.run("one")
    with pytest.raises(ProviderError, match="down"):
        agent.run("two")
    assert forgotten == [True]


def test_a_hint_is_forgotten_with_its_question(session: ServerSession) -> None:
    agent = Agent(session, ScriptedModel(Reply(""), Reply("done")), approve=lambda *_: False)
    agent.run("one")
    agent._provider = SmallWindow(3)
    assert agent.run("two") == "two"


def test_a_question_that_cannot_fit_is_an_error_and_the_chat_goes_on(
    session: ServerSession,
) -> None:
    agent = Agent(session, SmallWindow(1), approve=lambda *_: False)
    with pytest.raises(ProviderError, match="--num-ctx"):
        agent.run("one")
    agent._provider = SmallWindow(2)
    assert agent.run("two") == "two"


def test_a_model_that_never_answers_is_stopped(session: ServerSession) -> None:
    model = ScriptedModel(*[Reply("", [ToolCall("missing", {})]) for _ in range(MAX_STEPS)])
    assert "Stopped after" in Agent(session, model, approve=lambda *_: False).run("hi")


def test_an_interrupt_leaves_a_result_for_every_call(session: ServerSession) -> None:
    calls = [_delete(session), _delete(session)]
    agent = Agent(session, ScriptedModel(Reply("", calls)), approve=lambda *_: True)
    with patch.object(session, "call", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            agent.run("delete it")
    first, second = agent.messages[-2:]
    assert "may have taken effect" in first.content
    assert "Not run" in second.content


def test_no_real_tool_offers_confirmed_to_the_model() -> None:
    server = create_server(clients=list(CLIENT_MODULES), persona="platform-admin")
    model = ScriptedModel(Reply("hi"))
    with connect(server) as real:
        gated = [t.name for t in real.tools if "confirmed" in t.input_schema["properties"]]
        Agent(real, model, approve=lambda *_: False).run("hi")
    assert "delete_training_job" in gated
    assert not [tool.name for tool in model.tools if "confirmed" in tool.parameters["properties"]]
