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

"""Tests for core/prompts.py: client prompt registration, rendering and completion."""

import importlib
import re
import string
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import McpError

from kubeflow_mcp.core import prompts as prompts_module
from kubeflow_mcp.core.health import HEALTH_TOOLS
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.prompts import (
    ClientPrompt,
    CompletionSource,
    PromptArg,
    register_prompts,
)
from kubeflow_mcp.core.server import CLIENT_MODULES, create_server

JOBS = CompletionSource(tool="list_jobs", items="jobs", context=("namespace",))

DEBUG = ClientPrompt(
    name="debug-job",
    title="Debug a job",
    description="Debug a job.",
    template='get_job(name="{job_name}") in {namespace}.',
    tools=("list_jobs", "get_job"),
    arguments=(
        PromptArg("job_name", "Job name.", required=True, complete=JOBS),
        PromptArg("namespace", "Namespace.", default="the default namespace"),
    ),
)

SUBMIT = ClientPrompt(
    name="submit-job",
    title="Submit a job",
    description="Submit a job.",
    template="submit_job(confirmed=False) for {model}.",
    tools=("submit_job",),
    arguments=(PromptArg("model", "Model.", required=True),),
)


def _module(*prompts: ClientPrompt) -> SimpleNamespace:
    return SimpleNamespace(CLIENT_PROMPTS=list(prompts))


def _jobs(*names: str) -> dict[str, Any]:
    return {"success": True, "data": {"jobs": [{"name": n} for n in names]}}


def _server(
    *prompts: ClientPrompt,
    allowed: set[str] | None = None,
    call_tool: Any = None,
    suffix: str = "",
) -> FastMCP:
    mcp = FastMCP("test")
    register_prompts(
        mcp,
        {"test": _module(*prompts)},
        allowed if allowed is not None else {"list_jobs", "get_job", "submit_job"},
        call_tool=call_tool or MagicMock(return_value=_jobs()),
        suffix=suffix,
    )
    return mcp


async def _complete(mcp: FastMCP, prompt: str, arg: str, value: str, **context: str) -> Any:
    async with Client(mcp) as client:
        return await client.complete(
            {"type": "ref/prompt", "name": prompt},
            {"name": arg, "value": value},
            context_arguments=context or None,
        )


# ─── Registration ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("allowed", "expected"),
    [
        ({"list_jobs", "get_job", "submit_job"}, {"debug-job", "submit-job"}),
        ({"list_jobs", "get_job"}, {"debug-job"}),
        ({"get_job", "submit_job"}, {"submit-job"}),
        (set(), set()),
    ],
    ids=["all", "no-submit", "no-list", "none"],
)
async def test_prompt_listed_only_when_all_its_tools_are_allowed(
    allowed: set[str], expected: set[str]
) -> None:
    async with Client(_server(DEBUG, SUBMIT, allowed=allowed)) as client:
        assert {p.name for p in await client.list_prompts()} == expected


async def test_listed_prompt_carries_title_description_and_arguments() -> None:
    async with Client(_server(DEBUG)) as client:
        (prompt,) = await client.list_prompts()
    assert prompt.title == "Debug a job"
    assert prompt.description == "Debug a job."
    assert [(a.name, a.required) for a in prompt.arguments] == [
        ("job_name", True),
        ("namespace", False),
    ]


def test_module_without_prompts_registers_nothing() -> None:
    mcp = MagicMock()
    count = register_prompts(mcp, {"stub": SimpleNamespace()}, {"get_job"}, call_tool=MagicMock())
    assert count == 0
    mcp.add_prompt.assert_not_called()
    mcp.add_completion_handler.assert_not_called()


def test_duplicate_prompt_name_fails_fast() -> None:
    with pytest.raises(ValueError, match="Duplicate MCP prompt name 'debug-job'"):
        register_prompts(
            FastMCP("test"),
            {"a": _module(DEBUG), "b": _module(DEBUG)},
            {"list_jobs", "get_job"},
            call_tool=MagicMock(),
        )


def test_completion_source_must_be_one_of_the_prompt_tools() -> None:
    """A completion may only call a tool that already gates the prompt's visibility."""
    leaky = ClientPrompt(
        name="leaky",
        title="Leaky",
        description="Completes from a tool it does not declare.",
        template="get_job(name={job_name})",
        tools=("get_job",),
        arguments=(PromptArg("job_name", "Job.", required=True, complete=JOBS),),
    )
    with pytest.raises(ValueError, match="not one of its tools"):
        register_prompts(FastMCP("test"), {"t": _module(leaky)}, {"get_job"}, call_tool=MagicMock())


async def test_completions_capability_only_when_a_visible_prompt_completes() -> None:
    async with Client(_server(SUBMIT)) as client:
        assert client.server_capabilities.completions is None
    async with Client(_server(DEBUG, SUBMIT, allowed={"submit_job"})) as client:
        assert client.server_capabilities.completions is None
    async with Client(_server(DEBUG)) as client:
        assert client.server_capabilities.completions is not None


# ─── Rendering ───────────────────────────────────────────────────────────────


async def test_render_substitutes_arguments_and_defaults() -> None:
    async with Client(_server(DEBUG)) as client:
        given = await client.get_prompt("debug-job", {"job_name": "j1", "namespace": "team-a"})
        default = await client.get_prompt("debug-job", {"job_name": "j1"})
    assert given.messages[0].content.text == 'get_job(name="j1") in team-a.'
    assert default.messages[0].content.text == 'get_job(name="j1") in the default namespace.'


@pytest.mark.parametrize("arguments", [{}, {"job_name": ""}], ids=["absent", "empty"])
async def test_render_rejects_missing_required_argument(arguments: dict[str, str]) -> None:
    async with Client(_server(DEBUG)) as client:
        with pytest.raises(McpError):
            await client.get_prompt("debug-job", arguments)


async def test_render_appends_suffix() -> None:
    async with Client(_server(SUBMIT, suffix="TOOL ACCESS:\n- use execute_tool\n")) as client:
        result = await client.get_prompt("submit-job", {"model": "m"})
    assert result.messages[0].content.text == (
        "submit_job(confirmed=False) for m.\n\nTOOL ACCESS:\n- use execute_tool"
    )


async def test_render_embeds_client_resources_after_the_steps() -> None:
    guided = ClientPrompt(
        name="guided",
        title="Guided",
        description="Embeds a guide.",
        template="get_job()",
        tools=("get_job",),
        resources=("test://guides/troubleshooting",),
    )
    mcp = _server(guided)

    @mcp.resource("test://guides/troubleshooting")
    def troubleshooting() -> str:
        return "# Troubleshooting\n| Error | Fix |"

    async with Client(mcp) as client:
        result = await client.get_prompt("guided")

    text, embedded = result.messages
    assert text.content.text == "get_job()"
    assert embedded.role == "user"
    assert embedded.content.type == "resource"
    assert str(embedded.content.resource.uri) == "test://guides/troubleshooting"
    assert embedded.content.resource.text == "# Troubleshooting\n| Error | Fix |"


async def test_render_without_an_unavailable_resource() -> None:
    guided = ClientPrompt(
        name="guided",
        title="Guided",
        description="Embeds a guide that is not served.",
        template="get_job()",
        tools=("get_job",),
        resources=("test://guides/missing",),
    )
    async with Client(_server(guided)) as client:
        result = await client.get_prompt("guided")
    assert [m.content.text for m in result.messages] == ["get_job()"]


# ─── Completion ──────────────────────────────────────────────────────────────


async def test_completion_filters_candidates_by_typed_prefix() -> None:
    call_tool = MagicMock(return_value=_jobs("llama-ft", "llama-eval", "qwen-ft"))
    result = await _complete(_server(DEBUG, call_tool=call_tool), "debug-job", "job_name", "lla")
    assert result.values == ["llama-ft", "llama-eval"]
    call_tool.assert_called_once_with("list_jobs")


async def test_completion_forwards_typed_context_arguments() -> None:
    call_tool = MagicMock(return_value=_jobs("a"))
    mcp = _server(DEBUG, call_tool=call_tool)
    await _complete(mcp, "debug-job", "job_name", "", namespace="team-a")
    call_tool.assert_called_once_with("list_jobs", namespace="team-a")


# Completes from list_jobs like DEBUG, but stays visible when get_job is denied.
PICK = ClientPrompt(
    name="pick-job",
    title="Pick a job",
    description="Pick a job.",
    template="list_jobs() then {job_name}.",
    tools=("list_jobs",),
    arguments=(PromptArg("job_name", "Job name.", required=True, complete=JOBS),),
)


@pytest.mark.parametrize(
    ("prompt", "arg", "allowed"),
    [
        ("unknown", "job_name", None),
        ("debug-job", "namespace", None),
        ("debug-job", "unknown", None),
        ("debug-job", "job_name", {"list_jobs"}),
    ],
    ids=["unknown-prompt", "no-source", "unknown-arg", "hidden-prompt"],
)
async def test_completion_is_empty_without_calling_tools(
    prompt: str, arg: str, allowed: set[str] | None
) -> None:
    """A hidden prompt never completes, so completion cannot reveal what a persona can't."""
    call_tool = MagicMock(return_value=_jobs("a"))
    mcp = _server(DEBUG, PICK, allowed=allowed, call_tool=call_tool)
    result = await _complete(mcp, prompt, arg, "")
    assert result.values == []
    call_tool.assert_not_called()


async def test_completion_ignores_resource_template_references() -> None:
    call_tool = MagicMock(return_value=_jobs("a"))
    async with Client(_server(DEBUG, call_tool=call_tool)) as client:
        result = await client.complete(
            {"type": "ref/resource", "uri": "test://jobs/{job_name}"},
            {"name": "job_name", "value": ""},
        )
    assert result.values == []
    call_tool.assert_not_called()


@pytest.mark.parametrize(
    "outcome",
    [
        {"success": False, "error": "Forbidden", "error_code": "PERMISSION_DENIED"},
        {"success": True, "data": {}},
        {"success": True, "data": {"jobs": [{"name": 3}, "bad", {"other": "x"}]}},
        "not-a-dict",
        RuntimeError("cluster unreachable"),
    ],
    ids=["tool-error", "no-items", "malformed-items", "non-dict", "exception"],
)
async def test_completion_failure_yields_empty_completion(outcome: object) -> None:
    call_tool = MagicMock(side_effect=[outcome] if isinstance(outcome, Exception) else None)
    if not isinstance(outcome, Exception):
        call_tool.return_value = outcome
    result = await _complete(_server(DEBUG, call_tool=call_tool), "debug-job", "job_name", "")
    assert result.values == []


async def test_completion_reuses_results_within_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(prompts_module.time, "monotonic", lambda: clock[0])
    call_tool = MagicMock(return_value=_jobs("a1", "a2", "b1"))
    mcp = _server(DEBUG, call_tool=call_tool)

    assert (await _complete(mcp, "debug-job", "job_name", "a")).values == ["a1", "a2"]
    assert (await _complete(mcp, "debug-job", "job_name", "b")).values == ["b1"]
    assert call_tool.call_count == 1  # one list call serves the following keystrokes

    await _complete(mcp, "debug-job", "job_name", "", namespace="other")
    assert call_tool.call_count == 2  # different context, different cache entry

    clock[0] += prompts_module.COMPLETION_CACHE_TTL_SECONDS + 0.1
    await _complete(mcp, "debug-job", "job_name", "a")
    assert call_tool.call_count == 3  # expired


async def test_completion_does_not_cache_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rate-limit or breaker refusal must not blank suggestions for the whole TTL."""
    monkeypatch.setattr(prompts_module.time, "monotonic", lambda: 100.0)
    refused = {"success": False, "error": "Rate limit exceeded.", "error_code": "RATE_LIMITED"}
    call_tool = MagicMock(side_effect=[refused, _jobs("a1")])
    mcp = _server(DEBUG, call_tool=call_tool)

    assert (await _complete(mcp, "debug-job", "job_name", "a")).values == []
    assert (await _complete(mcp, "debug-job", "job_name", "a")).values == ["a1"]
    assert call_tool.call_count == 2


async def test_refused_list_drops_cached_names_of_that_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once a live list is refused, names fetched before the refusal are not replayed."""
    monkeypatch.setattr(prompts_module.time, "monotonic", lambda: 100.0)
    forbidden = {"success": False, "error": "Forbidden", "error_code": "PERMISSION_DENIED"}
    call_tool = MagicMock(side_effect=[_jobs("old-job"), forbidden, forbidden])
    mcp = _server(DEBUG, call_tool=call_tool)

    assert (await _complete(mcp, "debug-job", "job_name", "", namespace="a")).values == ["old-job"]
    # Access revoked: a different namespace misses the cache and is refused live ...
    assert (await _complete(mcp, "debug-job", "job_name", "", namespace="b")).values == []
    # ... which evicts namespace "a" too, so it is asked live again and refused.
    assert (await _complete(mcp, "debug-job", "job_name", "", namespace="a")).values == []
    assert call_tool.call_count == 3


async def test_completion_is_capped_at_the_protocol_limit() -> None:
    names = [f"job-{i:03d}" for i in range(150)]
    call_tool = MagicMock(return_value=_jobs(*names))
    result = await _complete(_server(DEBUG, call_tool=call_tool), "debug-job", "job_name", "")
    assert result.values == names[:100]
    assert result.has_more is True
    assert result.total == 150


# ─── create_server integration ───────────────────────────────────────────────


@pytest.fixture
def _restore_persona() -> Iterator[None]:
    previous = get_effective_persona()
    yield
    set_effective_persona(previous)


@pytest.mark.parametrize(
    ("persona", "policy", "expected"),
    [
        ("readonly", None, {"debug-failed-job"}),
        ("data-scientist", None, {"debug-failed-job", "fine-tune"}),
        ("platform-admin", {"read_only": True}, {"debug-failed-job"}),
        ("platform-admin", {"deny": ["fine_tune"]}, {"debug-failed-job"}),
        ("platform-admin", {"deny": ["get_training_logs"]}, {"fine-tune"}),
    ],
    ids=["readonly", "data-scientist", "read_only-policy", "deny-fine_tune", "deny-logs"],
)
async def test_server_prompts_follow_persona_and_policy(
    _restore_persona: None,
    tmp_policy_file: Callable[[dict[str, Any]], Path],
    persona: str,
    policy: dict[str, Any] | None,
    expected: set[str],
) -> None:
    tmp_policy_file({"policy": policy} if policy else {})
    async with Client(create_server(persona=persona)) as client:
        assert {p.name for p in await client.list_prompts()} == expected


@pytest.mark.parametrize("mode", ["progressive", "semantic"])
async def test_dynamic_modes_explain_tool_access_in_prompts(
    _restore_persona: None, mode: str
) -> None:
    async with Client(create_server(persona="readonly", mode=mode)) as client:
        result = await client.get_prompt("debug-failed-job", {"job_name": "j1"})
    assert f"TOOL ACCESS ({mode} mode)" in result.messages[0].content.text


async def test_full_mode_prompt_has_no_tool_access_note(_restore_persona: None) -> None:
    async with Client(create_server(persona="readonly")) as client:
        result = await client.get_prompt("debug-failed-job", {"job_name": "j1"})
    assert "TOOL ACCESS" not in result.messages[0].content.text


async def test_debug_prompt_embeds_the_served_troubleshooting_guide(_restore_persona: None) -> None:
    async with Client(create_server(persona="readonly")) as client:
        prompt = await client.get_prompt("debug-failed-job", {"job_name": "j1"})
        guide = await client.read_resource("trainer://guides/troubleshooting")
    embedded = prompt.messages[1].content.resource
    assert str(embedded.uri) == "trainer://guides/troubleshooting"
    assert embedded.text == guide[0].text


async def test_server_completes_job_names_from_list_training_jobs(
    _restore_persona: None, mock_trainer_client: MagicMock
) -> None:
    jobs = []
    for name in ("llama-ft-1", "llama-ft-2", "qwen-ft-1"):
        job = MagicMock()
        job.name = name
        jobs.append(job)
    mock_trainer_client.list_jobs.side_effect = lambda *a, **k: jobs

    mcp = create_server(persona="readonly")
    result = await _complete(mcp, "debug-failed-job", "job_name", "llama")
    assert result.values == ["llama-ft-1", "llama-ft-2"]


async def test_server_completes_runtimes_from_list_runtimes(
    _restore_persona: None, mock_trainer_client: MagicMock
) -> None:
    runtimes = []
    for name in ("torchtune-llama", "torchtune-qwen", "torch-distributed"):
        runtime = MagicMock()
        runtime.name = name
        runtimes.append(runtime)
    mock_trainer_client.list_runtimes.return_value = runtimes

    mcp = create_server(persona="data-scientist")
    result = await _complete(mcp, "fine-tune", "runtime", "torchtune")
    assert result.values == ["torchtune-llama", "torchtune-qwen"]


async def test_server_completion_honours_namespace_policy(
    _restore_persona: None,
    tmp_policy_file: Callable[[dict[str, Any]], Path],
    mock_trainer_client: MagicMock,
) -> None:
    """Completion runs the real tool, so its namespace allowlist applies."""
    tmp_policy_file({"policy": {"namespaces": ["team-a"]}})
    job = MagicMock()
    job.name = "team-a-job"
    mock_trainer_client.list_jobs.side_effect = lambda *a, **k: [job]

    mcp = create_server(persona="readonly")
    allowed = await _complete(mcp, "debug-failed-job", "job_name", "", namespace="team-a")
    denied = await _complete(mcp, "debug-failed-job", "job_name", "", namespace="team-b")
    assert allowed.values == ["team-a-job"]
    assert denied.values == []


# ─── Drift: every client's CLIENT_PROMPTS against its own contract ───────────

_KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_URI = re.compile(r"\b[a-z]+://[\w./-]+[\w/]")


def _client_modules() -> dict[str, Any]:
    modules = {}
    for name, path in CLIENT_MODULES.items():
        try:
            modules[name] = importlib.import_module(path)
        except ImportError:
            continue
    return modules


_MODULES = _client_modules()
_ALL_TOOLS = {f.__name__ for m in _MODULES.values() for f in getattr(m, "TOOLS", [])} | {
    f.__name__ for f in HEALTH_TOOLS
}
_SPECS: list[tuple[str, ModuleType, ClientPrompt]] = [
    (client, module, spec)
    for client, module in _MODULES.items()
    for spec in getattr(module, "CLIENT_PROMPTS", [])
]
_PROMPTS = [
    pytest.param(module, spec, id=f"{client}:{spec.name}") for client, module, spec in _SPECS
]


def test_some_client_ships_prompts() -> None:
    assert _PROMPTS


def test_prompt_names_are_unique_across_clients() -> None:
    names = [spec.name for _, _, spec in _SPECS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_prompt_name_is_kebab_case(module: ModuleType, spec: ClientPrompt) -> None:
    assert _KEBAB.match(spec.name), spec.name


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_prompt_tools_exist_in_its_client(module: ModuleType, spec: ClientPrompt) -> None:
    own = {f.__name__ for f in module.TOOLS}
    assert set(spec.tools) <= own, set(spec.tools) - own


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_every_tool_named_in_template_is_declared(module: ModuleType, spec: ClientPrompt) -> None:
    """Visibility is gated on ``tools``, so the template may not name any other tool."""
    named = set(re.findall(r"\b\w+\b", spec.template)) & _ALL_TOOLS
    assert named == set(spec.tools)


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_template_fields_match_arguments(module: ModuleType, spec: ClientPrompt) -> None:
    fields = {f for _, f, _, _ in string.Formatter().parse(spec.template) if f is not None}
    assert fields == {arg.name for arg in spec.arguments}


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_completion_sources_are_read_only_prompt_tools(
    module: ModuleType, spec: ClientPrompt
) -> None:
    for arg in spec.arguments:
        if arg.complete is None:
            continue
        assert arg.complete.tool in spec.tools
        assert module.CLIENT_TOOL_ANNOTATIONS[arg.complete.tool]["readOnlyHint"] is True
        assert set(arg.complete.context) <= {a.name for a in spec.arguments}


@pytest.mark.parametrize(("module", "spec"), _PROMPTS)
def test_prompt_resources_are_client_resources(module: ModuleType, spec: ClientPrompt) -> None:
    """Embedded and mentioned guides must be URIs this client actually serves."""
    served = set(getattr(module, "CLIENT_RESOURCES", {}))
    assert set(spec.resources) <= served
    assert set(_URI.findall(spec.template)) <= served
