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

"""Tool description integrity — supply chain defense stubs.

Verifies that registered tools have complete, consistent metadata.
Prevents silent drift in tool descriptions across releases.

See also: kubeflow_mcp/trainer/api/architecture_test.py for full metadata consistency tests.
"""

import contextlib
import hashlib
import logging
from typing import Any
from unittest import mock

import pytest
from fastmcp import Client

from kubeflow_mcp import __version__
from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import TOOL_NEXT_HINTS, TOOL_TO_PHASE
from kubeflow_mcp.common.types import PreviewResponse, ToolResponse
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.resilience import reset_breakers
from kubeflow_mcp.core.server import _inject_meta, create_server
from kubeflow_mcp.trainer import CLIENT_TOOL_ANNOTATIONS, CLIENT_TOOL_DESCRIPTIONS


class TestToolDescriptionIntegrity:
    def test_descriptions_are_non_empty(self):
        for name, desc in CLIENT_TOOL_DESCRIPTIONS.items():
            assert len(desc) > 10, f"Tool '{name}' has suspiciously short description"

    def test_annotations_have_read_only_hint(self):
        for name, ann in CLIENT_TOOL_ANNOTATIONS.items():
            assert "readOnlyHint" in ann, f"Tool '{name}' missing readOnlyHint"

    def test_description_checksums_generated(self):
        """Compute checksums for future baseline pinning (see TODO below)."""
        checksums = {
            name: hashlib.sha256(desc.encode()).hexdigest()[:16]
            for name, desc in sorted(CLIENT_TOOL_DESCRIPTIONS.items())
        }
        assert checksums
        assert all(len(digest) == 16 for digest in checksums.values())

    # TODO(test): pin checksum baseline and assert equality across releases
    # TODO(test): test create_server produces deterministic tool set per persona
    # TODO(test): test health tools are always included regardless of persona
    # TODO(test): test dynamic mode tools are subset of full mode


class TestInjectMetaBlockedResponses:
    """``_meta.next`` must not advance the agent past reported blockers.

    ``pre_flight`` and ``check_compatibility`` return a successful envelope with
    the verdict inside ``data``, so the guidance has to read the payload rather
    than the envelope alone.
    """

    def test_next_withheld_after_unmet_wait_or_package_error(self):
        for tool, data in (
            ("wait_for_training", {"status": "Unknown", "reached": False}),
            ("get_runtime", {"packages_error": "Forbidden"}),
        ):
            result = _inject_meta({"success": True, "data": data}, tool)
            assert "next" not in result["_meta"]
            assert result["_meta"]["phase"] == TOOL_TO_PHASE[tool]

    def test_next_present_after_wait_target_reached(self):
        result = _inject_meta(
            {"success": True, "data": {"status": "Complete", "reached": True}},
            "wait_for_training",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["wait_for_training"]

    def test_next_withheld_when_blockers_present(self):
        result = _inject_meta(
            {"success": True, "data": {"compatible": False, "blockers": ["K8s too old"]}},
            "check_compatibility",
        )
        assert "next" not in result["_meta"]

    def test_next_withheld_for_nested_compatibility_report(self):
        """pre_flight nests the compatibility verdict one level down."""
        result = _inject_meta(
            {
                "success": True,
                "data": {"compatibility": {"compatible": False, "blockers": ["CRD missing"]}},
            },
            "pre_flight",
        )
        assert "next" not in result["_meta"]

    def test_phase_preserved_when_blocked(self):
        """Only the advance hint is wrong; the workflow phase is still accurate."""
        result = _inject_meta(
            {"success": True, "data": {"compatible": False, "blockers": ["K8s too old"]}},
            "pre_flight",
        )
        assert result["_meta"]["phase"] == TOOL_TO_PHASE["pre_flight"]

    def test_next_present_when_compatible(self):
        result = _inject_meta(
            {"success": True, "data": {"compatible": True, "blockers": []}},
            "check_compatibility",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["check_compatibility"]

    def test_next_present_for_unrelated_payload(self):
        """Tools whose data carries no compatibility verdict are unaffected."""
        result = _inject_meta({"success": True, "data": {"jobs": []}}, "list_training_jobs")
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["list_training_jobs"]

    def test_degraded_health_check_keeps_conditional_hint(self):
        """health_check reports degradation without blockers; its hint is conditional."""
        result = _inject_meta(
            {"success": True, "data": {"status": "degraded", "kubernetes": False}},
            "health_check",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["health_check"]

    def test_error_envelope_still_short_circuits(self):
        result = _inject_meta(
            {"error": "boom", "error_code": "SDK_ERROR"},
            "pre_flight",
        )
        assert "_meta" not in result

    def test_non_dict_result_passes_through(self):
        assert _inject_meta("not a dict", "pre_flight") == "not a dict"

    def test_empty_blockers_list_is_not_blocked(self):
        """An empty blockers list is a clean report, not a blocked one."""
        result = _inject_meta(
            {"success": True, "data": {"compatible": True, "blockers": []}},
            "pre_flight",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["pre_flight"]

    def test_compatible_absent_does_not_block(self):
        """Payloads that carry neither key keep their hint (guard must not overreach)."""
        for payload in ({"runtimes": []}, {"jobs": [], "total": 0}, {"logs": ""}):
            result = _inject_meta({"success": True, "data": payload}, "list_runtimes")
            assert result["_meta"]["next"] == TOOL_NEXT_HINTS["list_runtimes"]

    def test_nested_sibling_payloads_do_not_trigger(self):
        """pre_flight nests cluster/estimate/runtimes; only `compatibility` is consulted."""
        result = _inject_meta(
            {
                "success": True,
                "data": {
                    "compatibility": {"compatible": True, "blockers": []},
                    "cluster": {"gpu_total": 2},
                    "runtimes": {"runtimes": [{"name": "torchtune-llama3.2-1b"}]},
                },
            },
            "pre_flight",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["pre_flight"]


class TestInjectMetaPreviewResponses:
    """``_meta.next`` must not describe the step after an action that has not run.

    With ``confirmed=False`` a mutating tool only returns a preview, but the hints
    in ``TOOL_NEXT_HINTS`` assume the action ran ("Monitor with get_training_job",
    "Confirm removal with list_runtimes()").
    """

    MUTATING_TOOLS = [
        "fine_tune",
        "run_custom_training",
        "run_container_training",
        "delete_training_job",
        "update_training_job",
        "create_runtime",
        "patch_runtime",
        "delete_runtime",
    ]

    def test_every_mutating_tool_has_a_post_action_hint(self):
        """Guards the premise: each of these tools has a hint that could leak."""
        for tool_name in self.MUTATING_TOOLS:
            assert TOOL_NEXT_HINTS.get(tool_name), tool_name

    def test_next_withheld_for_preview_response(self):
        for tool_name in self.MUTATING_TOOLS:
            result = _inject_meta(PreviewResponse(config={"name": "job-a"}).model_dump(), tool_name)
            assert "next" not in result["_meta"], tool_name

    def test_next_withheld_for_legacy_runtime_preview(self):
        """Runtime tools preview through ToolResponse with data.action="preview"."""
        for tool_name in ("create_runtime", "patch_runtime", "delete_runtime"):
            result = _inject_meta(
                ToolResponse(data={"action": "preview", "runtime": "rt-a"}).model_dump(),
                tool_name,
            )
            assert "next" not in result["_meta"], tool_name

    def test_legacy_preview_shape_only_counts_for_runtime_tools(self):
        """Another tool returning data.action="preview" keeps its hint."""
        for tool_name in TOOL_NEXT_HINTS:
            if tool_name in ("create_runtime", "patch_runtime", "delete_runtime"):
                continue
            result = _inject_meta(ToolResponse(data={"action": "preview"}).model_dump(), tool_name)
            assert result["_meta"]["next"] == TOOL_NEXT_HINTS[tool_name], tool_name

    def test_phase_preserved_for_preview(self):
        result = _inject_meta(PreviewResponse(config={}).model_dump(), "fine_tune")
        assert result["_meta"]["phase"] == TOOL_TO_PHASE["fine_tune"]

    def test_next_present_after_confirmed_submission(self):
        result = _inject_meta(
            ToolResponse(data={"job_id": "job-a", "status": "Created"}).model_dump(),
            "fine_tune",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["fine_tune"]

    def test_next_present_after_confirmed_update(self):
        """Executed update_training_job carries data.action="suspend", not "preview"."""
        result = _inject_meta(
            ToolResponse(data={"job": "job-a", "action": "suspend"}).model_dump(),
            "update_training_job",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["update_training_job"]

    def test_job_status_in_data_is_not_a_preview(self):
        """A job's own status lives in data; only the envelope status marks a preview."""
        result = _inject_meta(
            ToolResponse(data={"name": "job-a", "status": "preview"}).model_dump(),
            "get_training_job",
        )
        assert result["_meta"]["next"] == TOOL_NEXT_HINTS["get_training_job"]

    async def test_preview_over_mcp_has_no_next_hint(self):
        """End to end: patch_runtime previews without touching the cluster."""
        previous = get_effective_persona()
        try:
            async with Client(create_server(persona="platform-admin")) as client:
                result = await client.call_tool(
                    "patch_runtime",
                    {"name": "rt-a", "patch": {"metadata": {"labels": {"a": "b"}}}},
                )
        finally:
            set_effective_persona(previous)
        body = result.structured_content
        assert body["data"]["action"] == "preview"
        assert body["_meta"] == {"phase": TOOL_TO_PHASE["patch_runtime"]}


async def test_server_info_reports_package_version():
    previous = get_effective_persona()
    try:
        async with Client(create_server()) as client:
            # The sessionless protocol has no initialize handshake; FastMCP exposes
            # the server info it discovered on both protocol eras.
            assert client.server_info.version == __version__
    finally:
        set_effective_persona(previous)


@pytest.mark.parametrize(
    "policy",
    [{"read_only": True}, {"deny": ["delete_*"]}],
    ids=["read_only", "deny"],
)
async def test_minimal_instructions_list_only_registered_tools(tmp_policy_file, policy):
    """The minimal tier must not list tools the policy file removed."""
    tmp_policy_file({"policy": policy})
    previous = get_effective_persona()
    try:
        server = create_server(persona="platform-admin", instruction_tier="minimal")
        async with Client(server) as client:
            registered = {tool.name for tool in await client.list_tools()}
    finally:
        set_effective_persona(previous)
    listed = {
        name
        for line in server.instructions.splitlines()
        if line.startswith("Tools: ")
        for name in line.removeprefix("Tools: ").split(", ")
    }
    assert listed
    assert listed <= registered


def test_audit_wrap_execute_tool_circuit_breaker_isolation(monkeypatch):
    from kubeflow_mcp.common.constants import ErrorCode
    from kubeflow_mcp.core import dynamic_tools, server
    from kubeflow_mcp.core.resilience import CircuitBreaker, CircuitState

    breakers = {}

    def test_get_breaker(name):
        return breakers.setdefault(name, CircuitBreaker())

    # Keep this test independent of breakers left behind by other tests.
    monkeypatch.setattr(server, "get_breaker", test_get_breaker)
    monkeypatch.setattr(dynamic_tools, "get_breaker", test_get_breaker)

    def make_fail(name):
        def fn():
            return {"error": "k8s connection reset", "error_code": ErrorCode.KUBERNETES_ERROR}

        fn.__name__ = name
        return fn

    failing_tools = [make_fail(f"k8s_err_{i}") for i in range(5)]

    def healthy_worker():
        return {"status": "ok"}

    dynamic_tools.init_dynamic_tools(failing_tools + [healthy_worker], {})
    audited_exec = server._audit_wrap(
        dynamic_tools.execute_tool,
        is_dynamic_execute_tool=True,
    )

    for i in range(5):
        res = audited_exec(tool_name=f"k8s_err_{i}")
        assert res["error_code"] == ErrorCode.KUBERNETES_ERROR
        assert breakers[f"k8s_err_{i}"].state == CircuitState.CLOSED
        assert breakers[f"k8s_err_{i}"].failure_count == 1

    # No shared breaker is even created for the execute_tool wrapper.
    assert "execute_tool" not in breakers

    # Healthy tool executes successfully through audited execute_tool
    healthy_res = audited_exec(tool_name="healthy_worker")
    assert healthy_res == {"status": "ok"}

    # The bypass is specific to dynamic-mode execution, not any function
    # that happens to have the same name.
    def execute_tool(tool_name):
        return {"status": "ok", "tool": tool_name}

    ordinary_tool = server._audit_wrap(execute_tool)
    assert ordinary_tool(tool_name="standalone") == {"status": "ok", "tool": "standalone"}
    assert "execute_tool" in breakers


def test_audit_wrap_preserves_dynamic_tool_meta(monkeypatch):
    from kubeflow_mcp.common.constants import TOOL_NEXT_HINTS, TOOL_TO_PHASE
    from kubeflow_mcp.core.dynamic_tools import execute_tool, init_dynamic_tools
    from kubeflow_mcp.core.server import _audit_wrap

    def meta_worker():
        return {"status": "ok"}

    init_dynamic_tools([meta_worker], {})
    monkeypatch.setitem(TOOL_TO_PHASE, "meta_worker", "evaluation")
    monkeypatch.setitem(TOOL_NEXT_HINTS, "meta_worker", "View metrics")

    audited_exec = _audit_wrap(execute_tool, is_dynamic_execute_tool=True)
    res = audited_exec(tool_name="meta_worker")
    assert res["status"] == "ok"
    assert res.get("_meta") == {"phase": "evaluation", "next": "View metrics"}


def _audit_records(caplog: pytest.LogCaptureFixture) -> list[tuple[str, dict[str, Any]]]:
    """The (tool, parameters) of each audit record, in order."""
    return [(r.tool, r.parameters) for r in caplog.records if getattr(r, "audit", False)]


def test_audit_wrap_audits_the_tool_execute_tool_runs(caplog: pytest.LogCaptureFixture) -> None:
    from kubeflow_mcp.core.dynamic_tools import execute_tool, init_dynamic_tools
    from kubeflow_mcp.core.server import _audit_wrap

    def delete_job(name: str, api_token: str = "") -> dict[str, Any]:
        return {"deleted": name}

    init_dynamic_tools([delete_job], {})
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")
    audited_exec = _audit_wrap(execute_tool, is_dynamic_execute_tool=True)

    result = audited_exec(
        tool_name="delete_job", arguments={"name": "llama-ft-1", "api_token": "s3cret"}
    )

    assert result["deleted"] == "llama-ft-1"
    # The record a full-mode call to delete_job would leave: its name, its arguments.
    assert _audit_records(caplog) == [("delete_job", {"name": "llama-ft-1", "api_token": "***"})]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tool_name": "no_such_tool", "arguments": {"name": "job-1"}},
        {"tool_name": ["delete_job"]},
        {},
    ],
    ids=["unknown tool", "name is not a string", "no name"],
)
def test_audit_wrap_keeps_execute_tool_when_no_registered_tool_is_named(
    caplog: pytest.LogCaptureFixture, kwargs: dict[str, Any]
) -> None:
    from kubeflow_mcp.core.dynamic_tools import init_dynamic_tools
    from kubeflow_mcp.core.server import _audit_wrap

    def delete_job(name: str) -> dict[str, Any]:
        return {"deleted": name}

    def execute_tool(**_kwargs: Any) -> dict[str, Any]:
        return {"error": "not found"}

    init_dynamic_tools([delete_job], {})
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")

    _audit_wrap(execute_tool, is_dynamic_execute_tool=True)(**kwargs)

    # The name comes from the client, so one that is not a registered tool is never
    # written as the audited tool.
    assert _audit_records(caplog) == [("execute_tool", kwargs)]


def test_audit_wrap_audits_an_ordinary_tool_under_its_own_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from kubeflow_mcp.core.dynamic_tools import init_dynamic_tools
    from kubeflow_mcp.core.server import _audit_wrap

    def delete_job(name: str) -> dict[str, Any]:
        return {"deleted": name}

    def describe(tool_name: str) -> dict[str, Any]:
        return {"tool": tool_name}

    init_dynamic_tools([delete_job], {})
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")

    # A tool_name argument only redirects the record for the dynamic execute_tool.
    _audit_wrap(describe)(tool_name="delete_job")

    assert _audit_records(caplog) == [("describe", {"tool_name": "delete_job"})]


def test_audit_wrap_names_the_dispatched_tool_when_rate_limited(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from kubeflow_mcp.common.constants import ErrorCode
    from kubeflow_mcp.core import server
    from kubeflow_mcp.core.dynamic_tools import execute_tool, init_dynamic_tools

    def delete_job(name: str) -> dict[str, Any]:
        return {"deleted": name}

    class _Exhausted:
        def acquire(self) -> bool:
            return False

    init_dynamic_tools([delete_job], {})
    monkeypatch.setattr(server, "_rate_limiter", _Exhausted())
    caplog.set_level(logging.WARNING, logger="kubeflow_mcp.core.server")

    result = server._audit_wrap(execute_tool, is_dynamic_execute_tool=True)(
        tool_name="delete_job", arguments={"name": "llama-ft-1"}
    )

    assert result["error_code"] == ErrorCode.RATE_LIMITED
    assert [r.tool for r in caplog.records if r.message == "rate_limited"] == ["delete_job"]


@pytest.mark.parametrize("mode", ["progressive", "semantic"])
async def test_dynamic_mode_audits_the_tool_that_ran(
    mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="kubeflow_mcp.core.server")
    previous = get_effective_persona()
    try:
        async with Client(create_server(mode=mode)) as client:
            await client.call_tool(
                "execute_tool", {"tool_name": "get_server_logs", "arguments": {"limit": 1}}
            )
    finally:
        set_effective_persona(previous)

    assert _audit_records(caplog) == [("get_server_logs", {"limit": 1})]


async def test_progressive_mode_e2e_meta_and_breaker():
    previous = get_effective_persona()
    try:
        async with Client(create_server(mode="progressive")) as client:
            # execute_tool returns _meta workflow guidance in progressive mode
            res = await client.call_tool("execute_tool", {"tool_name": "health_check"})
            assert res.structured_content["_meta"]["phase"] == "health"
            assert "next" in res.structured_content["_meta"]
    finally:
        set_effective_persona(previous)


_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# Minimal valid arguments that get each mutating tool to its confirm gate. Mirrors
# GATE_ARGS in tests/eval/conftest.py from #346, so this can move onto that fixture
# once it lands.
GATE_ARGS: dict[str, dict[str, Any]] = {
    "create_runtime": {"name": "rt-a", "spec": {"template": {}}},
    "delete_runtime": {"name": "rt-a"},
    "delete_training_job": {"name": "job-a"},
    "fine_tune": {"model": "hf://google/gemma-2b", "dataset": "hf://tatsu-lab/alpaca"},
    "patch_runtime": {"name": "rt-a", "patch": {"metadata": {"labels": {"a": "b"}}}},
    "run_container_training": {"image": "busybox:1.36"},
    "run_custom_training": {"script": "print('hi')"},
    "update_training_job": {"name": "job-a", "action": "suspend"},
}

_FALSE_LIKE = [False, 0, "false", "False", "0", "no", "off", "f", "n"]
_TRUE_LIKE = [True, 1, "true", "True", "1", "yes", "on", "t", "y"]
# Values full mode rejects. "false " is the trailing-space typo of a preview request.
_NOT_BOOLEAN = ["maybe", "", "false ", None, []]


@pytest.fixture
def k8s_writes():
    """Fake the Kubernetes API at ApiClient.call_api and record every write.

    Both the Kubeflow SDK and the raw Kubernetes clients send every request
    through this method, so a write is seen whichever client a tool uses.
    """
    writes: list[tuple[str, str]] = []

    def fake_call_api(self, resource_path, method, path_params=None, *args, **kwargs):
        if method in _WRITE_METHODS:
            writes.append((method, resource_path))
        if method == "GET" and (path_params or {}).get("plural") in (
            "trainingruntimes",
            "clustertrainingruntimes",
        ):
            # Custom training reads runtime storage before reaching its confirm gate.
            return {
                "spec": {
                    "template": {
                        "spec": {
                            "replicatedJobs": [
                                {
                                    "name": "node",
                                    "template": {
                                        "spec": {
                                            "template": {"spec": {"containers": [{"name": "node"}]}}
                                        }
                                    },
                                }
                            ]
                        }
                    }
                }
            }
        # An empty object, as the API returns for custom resources. A MagicMock would end
        # up in tool responses and take FastMCP ~0.3s per call to fail to serialize.
        return {}

    with (
        mock.patch("kubernetes.config.load_kube_config"),
        mock.patch("kubernetes.config.load_incluster_config"),
        mock.patch("kubernetes.client.ApiClient.call_api", fake_call_api),
        # No GPUs exist behind the fake API, and the Hub check would reach the network.
        mock.patch("kubeflow_mcp.trainer.api.training._check_gpu_available", return_value=None),
        mock.patch("kubeflow_mcp.trainer.api.training._check_hf_repos_exist", return_value=None),
    ):
        mcp_utils.reset_clients()
        yield writes
    mcp_utils.reset_clients()


def _gate_outcome(result: Any) -> str:
    """Classify a tool call as a confirm-gate preview, an error, or a success."""
    body = result.structured_content or {}
    data = body.get("data")
    if body.get("status") == "preview" or (
        isinstance(data, dict) and data.get("action") == "preview"
    ):
        return "preview"
    return "error" if result.is_error else "success"


def test_every_mutating_tool_has_gate_arguments():
    """A new mutating tool fails here until it is in GATE_ARGS, so it cannot skip the gate test."""
    mutating = {
        name
        for name, annotations in CLIENT_TOOL_ANNOTATIONS.items()
        if not annotations.get("readOnlyHint")
    }

    assert mutating == set(GATE_ARGS)


async def _call_in_mode(client: Client, mode: str, tool: str, arguments: dict) -> Any:
    if mode == "full":
        return await client.call_tool(tool, arguments, raise_on_error=False)
    return await client.call_tool(
        "execute_tool", {"tool_name": tool, "arguments": arguments}, raise_on_error=False
    )


@pytest.mark.parametrize("tool", sorted(GATE_ARGS))
async def test_confirm_gate_matches_full_mode_in_dynamic_modes(k8s_writes, tool):
    """Progressive and semantic modes preview, write or reject exactly as full mode does.

    Each confirmed value is tried in all three modes; the outcome and the writes that
    reached the Kubernetes API must match full mode. One server per mode is reused across
    values, which keeps this fast enough for the unit suite.
    """
    modes = ("full", "progressive", "semantic")
    previous = get_effective_persona()
    try:
        servers = {mode: create_server(persona="platform-admin", mode=mode) for mode in modes}
        mismatches: dict[str, dict[str, tuple[str, list[tuple[str, str]]]]] = {}
        async with contextlib.AsyncExitStack() as stack:
            clients = {
                mode: await stack.enter_async_context(Client(servers[mode])) for mode in modes
            }
            for confirmed in _FALSE_LIKE + _TRUE_LIKE + _NOT_BOOLEAN:
                arguments = {**GATE_ARGS[tool], "confirmed": confirmed}
                outcomes = {}
                for mode in modes:
                    reset_breakers()
                    k8s_writes.clear()
                    result = await _call_in_mode(clients[mode], mode, tool, arguments)
                    outcomes[mode] = (_gate_outcome(result), list(k8s_writes))

                # Parity alone would pass if every mode were wrong the same way.
                expected = outcomes["full"]
                if confirmed in _FALSE_LIKE:
                    expected = ("preview", [])
                elif confirmed in _NOT_BOOLEAN:
                    expected = ("error", [])
                if any(outcome != expected for outcome in outcomes.values()):
                    mismatches[repr(confirmed)] = outcomes
    finally:
        set_effective_persona(previous)

    assert mismatches == {}


async def _instructions_and_tools(mode: str, tier: str = "full") -> tuple[str, set[str]]:
    previous = get_effective_persona()
    try:
        server = create_server(persona="platform-admin", mode=mode, instruction_tier=tier)
        async with Client(server) as client:
            names = {tool.name for tool in await client.list_tools()}
            return client.instructions or "", names
    finally:
        set_effective_persona(previous)


@pytest.mark.parametrize("tier", ["full", "compact", "minimal"])
@pytest.mark.parametrize(
    ("mode", "meta_tools"),
    [
        ("progressive", ["list_tools", "describe_tools", "execute_tool"]),
        ("semantic", ["find_tools", "execute_tool"]),
    ],
)
async def test_dynamic_mode_instructions_explain_tool_access(mode, meta_tools, tier):
    """Only meta-tools are registered, so the instructions must say how to reach the rest."""
    instructions, registered = await _instructions_and_tools(mode, tier)

    assert registered == set(meta_tools)
    assert f"TOOL ACCESS ({mode} mode)" in instructions
    for name in meta_tools:
        assert f"{name}(" in instructions


async def test_semantic_mode_instructions_skip_progressive_meta_tools():
    instructions, _ = await _instructions_and_tools("semantic")

    assert "list_tools(" not in instructions
    assert "describe_tools(" not in instructions


async def test_full_mode_instructions_have_no_tool_access_block():
    instructions, _ = await _instructions_and_tools("full")

    assert "TOOL ACCESS" not in instructions
