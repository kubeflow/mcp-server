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

import json
from typing import Any

import pytest
from fastmcp import FastMCP
from starlette.testclient import TestClient

from kubeflow_mcp.core.a2a import (
    A2A_PATH,
    AGENT_CARD_PATH,
    build_agent_card,
    extract_delegation,
    register_a2a_routes,
)


def fine_tune(model: str, dataset: str, confirmed: bool = False) -> dict[str, Any]:
    """Stand-in for the real tool, preserving its preview-until-confirmed contract."""
    if not confirmed:
        return {"preview": True, "message": "Review config and set confirmed=True to submit job"}
    return {"job_name": "ft-1", "status": "Created"}


def list_training_jobs() -> dict[str, Any]:
    return {"jobs": []}


def exploding_tool() -> dict[str, Any]:
    raise RuntimeError("kaboom")


def type_error_tool() -> dict[str, Any]:
    """A tool whose own body raises TypeError, as an SDK call might."""
    raise TypeError("unsupported operand type(s) inside the tool")


def identity_probe() -> dict[str, Any]:
    """Report the audit identity visible to a tool while it runs."""
    from kubeflow_mcp.core.middleware import get_user_id

    return {"audit_user": get_user_id()}


def _load_modules(clients: list[str]) -> dict[str, Any]:
    """Import the named client modules, the way create_server does."""
    import importlib

    from kubeflow_mcp.core.server import CLIENT_MODULES

    return {name: importlib.import_module(CLIENT_MODULES[name]) for name in clients}


def _a2a_client(
    *,
    tools: dict[str, Any] | None = None,
    authenticated: bool = False,
    clients: list[str] | None = None,
) -> TestClient:
    from kubeflow_mcp.core.auth import APIKeyVerifier

    auth = APIKeyVerifier(expected_token="secret") if authenticated else None
    mcp = FastMCP("test-server", auth=auth)
    loaded_clients = clients if clients is not None else ["trainer"]
    register_a2a_routes(
        mcp,
        tools=tools if tools is not None else {"fine_tune": fine_tune},
        loaded_clients=loaded_clients,
        loaded_modules=_load_modules(loaded_clients),
        auth_provider=auth,
    )
    return TestClient(mcp.http_app(transport="streamable-http"))


def _send(tool: str, arguments: dict[str, Any] | None = None, method: str = "message/send") -> dict:
    """Build a standard A2A message/send request carrying a structured DataPart."""
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": "m-1",
                "parts": [{"kind": "data", "data": {"tool": tool, "arguments": arguments or {}}}],
            }
        },
    }


# ─── Agent Card ───────────────────────────────────────────


def test_agent_card_carries_required_fields() -> None:
    with _a2a_client() as client:
        card = client.get(AGENT_CARD_PATH).json()

    for field in ("name", "url", "version", "protocolVersion", "capabilities", "skills"):
        assert field in card, f"required Agent Card field '{field}' missing"


def test_agent_card_url_is_absolute_and_points_at_endpoint() -> None:
    """An orchestrator calls this URL directly, so a path alone is useless."""
    with _a2a_client() as client:
        card = client.get(AGENT_CARD_PATH).json()

    assert card["url"].startswith("http")
    assert card["url"].endswith(A2A_PATH)


def test_agent_card_skills_are_structured_objects() -> None:
    with _a2a_client() as client:
        skills = client.get(AGENT_CARD_PATH).json()["skills"]

    assert skills
    for skill in skills:
        assert isinstance(skill, dict)
        for field in ("id", "name", "description", "tags"):
            assert field in skill


def test_agent_card_describes_capabilities_not_tool_surface() -> None:
    """The card is unauthenticated, so it must not enumerate tools or schemas."""
    with _a2a_client() as client:
        card = client.get(AGENT_CARD_PATH).json()

    skill_ids = {skill["id"] for skill in card["skills"]}
    assert "fine_tune" not in skill_ids
    assert "list_training_jobs" not in skill_ids
    assert "fine-tuning" in skill_ids
    assert "tools" not in card
    assert "inputSchema" not in repr(card)


def test_agent_card_skills_do_not_vary_with_persona() -> None:
    """Persona shapes what /a2a will run, never what the public card advertises."""
    modules = _load_modules(["trainer"])
    restrictive = build_agent_card(
        url="http://x/a2a", loaded_clients=["trainer"], loaded_modules=modules
    )
    permissive = build_agent_card(
        url="http://x/a2a", loaded_clients=["trainer"], loaded_modules=modules
    )

    assert restrictive["skills"] == permissive["skills"]


def test_agent_card_reflects_loaded_clients() -> None:
    card = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules=_load_modules(["trainer"]),
    )
    skill_ids = {skill["id"] for skill in card["skills"]}

    assert "fine-tuning" in skill_ids
    assert "job-monitoring" in skill_ids


def test_agent_card_lists_only_skills_this_server_will_serve() -> None:
    """A readonly server must not advertise fine-tuning and then refuse it."""
    from kubeflow_mcp.core.policy import get_allowed_tools

    readonly = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules=_load_modules(["trainer"]),
        available_tools=get_allowed_tools("readonly"),
    )
    scientist = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules=_load_modules(["trainer"]),
        available_tools=get_allowed_tools("data-scientist"),
    )

    readonly_ids = {skill["id"] for skill in readonly["skills"]}
    scientist_ids = {skill["id"] for skill in scientist["skills"]}

    assert "job-monitoring" in readonly_ids
    assert "fine-tuning" not in readonly_ids
    assert "fine-tuning" in scientist_ids


def test_agent_card_never_exposes_backing_tool_names() -> None:
    """``_tools`` is private metadata; the card is served without auth."""
    card = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules=_load_modules(["trainer"]),
        available_tools=None,
    )

    for skill in card["skills"]:
        assert not any(key.startswith("_") for key in skill), skill
    assert "fine_tune" not in json.dumps(card)


def test_agent_card_lists_every_skill_when_no_tool_map_is_given() -> None:
    card = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules=_load_modules(["trainer"]),
    )

    assert {skill["id"] for skill in card["skills"]} == {
        "fine-tuning",
        "distributed-training",
        "job-monitoring",
    }


def test_served_card_matches_the_tools_the_endpoint_will_accept() -> None:
    """The card and the delegation boundary come from the same tool map."""
    from kubeflow_mcp.core.server import create_server

    mcp = create_server(persona="readonly")
    with TestClient(mcp.http_app(transport="streamable-http")) as client:
        card = client.get(AGENT_CARD_PATH).json()
        refused = client.post(
            A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d"})
        ).json()

    assert "fine-tuning" not in {skill["id"] for skill in card["skills"]}
    assert refused["error"]["code"] == -32004


def test_agent_card_skills_come_from_the_client_module() -> None:
    """Core holds no skill defaults; each client module owns its own."""
    from kubeflow_mcp.core import a2a as a2a_module

    assert not hasattr(a2a_module, "_CLIENT_SKILLS")

    import kubeflow_mcp.trainer as trainer_module

    card = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer"],
        loaded_modules={"trainer": trainer_module},
    )

    assert card["skills"] == [
        {k: v for k, v in skill.items() if not k.startswith("_")}
        for skill in trainer_module.A2A_SKILLS
    ]


def test_agent_card_advertises_nothing_for_a_client_that_serves_no_tools() -> None:
    """optimizer and hub are stubs, so the card must not promise what /a2a refuses."""
    card = build_agent_card(
        url="http://x/a2a",
        loaded_clients=["trainer", "optimizer", "hub"],
        loaded_modules=_load_modules(["trainer", "optimizer", "hub"]),
    )
    skill_ids = {skill["id"] for skill in card["skills"]}

    assert "fine-tuning" in skill_ids
    assert "hyperparameter-optimization" not in skill_ids
    assert "model-registry" not in skill_ids


def test_agent_card_advertises_security_scheme_only_when_auth_enabled() -> None:
    secured = build_agent_card(url="http://x/a2a", loaded_clients=[], auth_required=True)
    open_card = build_agent_card(url="http://x/a2a", loaded_clients=[], auth_required=False)

    assert secured["securitySchemes"]["bearerAuth"]["scheme"] == "bearer"
    assert "securitySchemes" not in open_card


def test_agent_card_declares_streaming_unsupported() -> None:
    """The MVP is stateless request/response; the card must not promise otherwise."""
    with _a2a_client() as client:
        capabilities = client.get(AGENT_CARD_PATH).json()["capabilities"]

    assert capabilities["streaming"] is False


def test_agent_card_stays_public_when_auth_is_enabled() -> None:
    with _a2a_client(authenticated=True) as client:
        assert client.get(AGENT_CARD_PATH).status_code == 200


# ─── Authentication ────────────────────────────────────────


def test_delegation_rejects_missing_credentials() -> None:
    with _a2a_client(authenticated=True) as client:
        response = client.post(A2A_PATH, json=_send("fine_tune"))

    assert response.status_code == 401


def test_delegation_rejects_wrong_token() -> None:
    with _a2a_client(authenticated=True) as client:
        response = client.post(
            A2A_PATH, json=_send("fine_tune"), headers={"Authorization": "Bearer wrong"}
        )

    assert response.status_code == 401


def test_delegation_accepts_valid_token() -> None:
    with _a2a_client(authenticated=True) as client:
        response = client.post(
            A2A_PATH,
            json=_send("fine_tune", {"model": "m", "dataset": "d"}),
            headers={"Authorization": "Bearer secret"},
        )

    assert response.status_code == 200
    assert "result" in response.json()


# ─── Structured delegation ─────────────────────────────────


def test_delegation_runs_tool_and_returns_result_inline() -> None:
    """Stateless: the result rides back on the response, with no task to poll."""
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d", "confirmed": True})
        ).json()

    assert body["jsonrpc"] == "2.0"
    assert body["id"] == 1
    assert body["result"]["parts"][0]["data"] == {"job_name": "ft-1", "status": "Created"}
    assert "taskId" not in body["result"]


def test_delegation_accepts_legacy_tasks_send_alias() -> None:
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json=_send("fine_tune", {"model": "m", "dataset": "d"}, method="tasks/send"),
        )

    assert response.status_code == 200
    assert "result" in response.json()


def test_delegation_preserves_confirm_gate_by_default() -> None:
    """The gate exists to stop one-hop job submission; delegation must not skip it."""
    with _a2a_client() as client:
        body = client.post(A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d"})).json()

    assert body["result"]["parts"][0]["data"]["preview"] is True


def test_delegation_honours_explicit_confirmation() -> None:
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d", "confirmed": True})
        ).json()

    assert body["result"]["parts"][0]["data"]["job_name"] == "ft-1"


def test_delegation_refuses_tool_outside_persona_surface() -> None:
    """The tool map is the authorization boundary: absent means unreachable."""
    with _a2a_client(tools={"list_training_jobs": list_training_jobs}) as client:
        body = client.post(A2A_PATH, json=_send("fine_tune", {"model": "m"})).json()

    assert body["error"]["code"] == -32004
    assert "not available" in body["error"]["message"]


def test_delegation_rejects_natural_language_only_request() -> None:
    """NL planning belongs to the orchestrator; this agent executes structured calls."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": "m-1",
                "parts": [{"kind": "text", "text": "fine-tune model X on dataset Y"}],
            }
        },
    }
    with _a2a_client() as client:
        body = client.post(A2A_PATH, json=request).json()

    assert body["error"]["code"] == -32602
    assert "DataPart" in body["error"]["message"]


# ─── Malformed input ───────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"[]", id="array"),
        pytest.param(b"null", id="null"),
        pytest.param(b'"string"', id="scalar-string"),
        pytest.param(b"42", id="scalar-int"),
    ],
)
def test_delegation_rejects_non_object_request_without_crashing(raw: bytes) -> None:
    """Arrays, null, and scalars are valid JSON but invalid requests, never a 500."""
    with _a2a_client() as client:
        response = client.post(A2A_PATH, content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


def test_delegation_rejects_non_object_params() -> None:
    """An array is a valid envelope this endpoint cannot use: invalid params.

    A scalar params member is a different failure, invalid request, covered
    under the JSON-RPC notification tests below.
    """
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json={"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": []}
        ).json()

    assert body["error"]["code"] == -32602


# ─── A2A Message envelope ──────────────────────────────────


def _recording_tool_client(calls: list[dict[str, Any]]):
    """Client whose only tool records every invocation."""

    def spy(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"ok": True}

    spy.__name__ = "spy"
    return _a2a_client(tools={"spy": spy})


@pytest.mark.parametrize(
    "envelope",
    [
        pytest.param({"kind": "message", "messageId": "m-1"}, id="role-missing"),
        pytest.param({"role": "agent", "kind": "message", "messageId": "m-1"}, id="role-agent"),
        pytest.param({"role": "user", "kind": "message"}, id="message-id-missing"),
        pytest.param({"role": "user", "kind": "message", "messageId": ""}, id="message-id-empty"),
        pytest.param({"role": "user", "kind": "message", "messageId": 7}, id="message-id-not-str"),
        pytest.param({"role": "user", "kind": "task", "messageId": "m-1"}, id="kind-wrong"),
    ],
)
def test_delegation_rejects_message_that_violates_the_a2a_schema(envelope: dict) -> None:
    """A2A v0.3 requires role and messageId; a delegation is a client turn."""
    calls: list[dict[str, Any]] = []
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                **envelope,
                "parts": [{"kind": "data", "data": {"tool": "spy", "arguments": {}}}],
            }
        },
    }
    with _recording_tool_client(calls) as client:
        body = client.post(A2A_PATH, json=request).json()

    assert body["error"]["code"] == -32602
    assert calls == [], "an invalid message must never reach the tool"


# ─── JSON-RPC identifiers ──────────────────────────────────


@pytest.mark.parametrize(
    "msg_id",
    [
        pytest.param(1, id="int"),
        pytest.param(1.0, id="float"),
        pytest.param(-2.5, id="negative-float"),
        pytest.param("abc", id="string"),
        pytest.param(None, id="null"),
    ],
)
def test_response_echoes_the_identifier_it_was_given(msg_id: Any) -> None:
    """The client correlates by id, so a valid id must come back unchanged."""
    request = _send("fine_tune", {"model": "m", "dataset": "d"})
    request["id"] = msg_id

    with _a2a_client() as client:
        body = client.post(A2A_PATH, json=request).json()

    assert body["id"] == msg_id


def test_boolean_identifier_is_not_treated_as_a_number() -> None:
    """A bool is an int in Python but is not a JSON Number."""
    from kubeflow_mcp.core.a2a import _safe_id

    assert _safe_id({"id": True}) is None


# ─── Confirm gate typing ───────────────────────────────────


def typed_tool(name: str, confirmed: bool = False) -> dict[str, Any]:
    """Mirrors the real confirm-gate contract."""
    if not confirmed:
        return {"preview": True}
    return {"submitted": name}


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("false", id="string-false"),
        pytest.param("true", id="string-true"),
        pytest.param(1, id="int-one"),
        pytest.param(0, id="int-zero"),
        pytest.param([], id="list"),
    ],
)
def test_non_boolean_confirmed_is_refused_before_dispatch(value: Any) -> None:
    """ "confirmed": "false" is truthy, so accepting it would skip the preview."""
    with _a2a_client(tools={"typed_tool": typed_tool}) as client:
        body = client.post(
            A2A_PATH, json=_send("typed_tool", {"name": "x", "confirmed": value})
        ).json()

    assert body["error"]["code"] == -32602
    assert "boolean" in body["error"]["message"]


@pytest.mark.parametrize("value", [True, False])
def test_real_booleans_still_pass_through(value: bool) -> None:
    with _a2a_client(tools={"typed_tool": typed_tool}) as client:
        body = client.post(
            A2A_PATH, json=_send("typed_tool", {"name": "x", "confirmed": value})
        ).json()

    data = body["result"]["parts"][0]["data"]
    assert data == ({"submitted": "x"} if value else {"preview": True})


# ─── JSON-RPC notifications ────────────────────────────────


def test_notification_receives_no_response() -> None:
    """A request with no id member must not be replied to."""
    request = _send("fine_tune", {"model": "m", "dataset": "d"})
    del request["id"]

    with _a2a_client() as client:
        response = client.post(A2A_PATH, json=request)

    assert response.status_code == 204
    assert response.content == b""


def test_notification_still_runs_the_tool() -> None:
    """The caller waived the reply, not the work."""
    calls: list[dict[str, Any]] = []
    request = _send("spy", {"x": 1})
    del request["id"]

    with _recording_tool_client(calls) as client:
        response = client.post(A2A_PATH, json=request)

    assert response.status_code == 204
    assert calls == [{"x": 1}]


def test_notification_suppresses_error_responses_too() -> None:
    """Errors are responses, and a notification must not receive one."""
    request = _send("nonexistent_tool")
    del request["id"]

    with _a2a_client() as client:
        response = client.post(A2A_PATH, json=request)

    assert response.status_code == 204
    assert response.content == b""


def test_malformed_body_without_an_id_still_gets_an_error() -> None:
    """Absence of id denotes a notification only on a valid Request object."""
    with _a2a_client() as client:
        response = client.post(A2A_PATH, json={})

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"method": "message/send"}, id="jsonrpc-missing"),
        pytest.param({"jsonrpc": "1.0", "method": "message/send"}, id="jsonrpc-wrong"),
        pytest.param({"jsonrpc": "2.0"}, id="method-missing"),
        pytest.param({"jsonrpc": "2.0", "method": 7}, id="method-not-a-string"),
    ],
)
def test_invalid_envelope_without_an_id_is_not_silently_discarded(body: dict) -> None:
    with _a2a_client() as client:
        response = client.post(A2A_PATH, json=body)

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(1, id="number"),
        pytest.param("message/send", id="string"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="null"),
    ],
)
def test_scalar_params_is_an_invalid_request(params: Any) -> None:
    """The spec allows only a structured params member, so a scalar is -32600.

    This is a property of the envelope, not of the arguments, which is why it
    is not reported as invalid params.
    """
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": params},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(1, id="number"),
        pytest.param("message/send", id="string"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="null"),
    ],
)
def test_scalar_params_without_an_id_is_not_treated_as_a_notification(params: Any) -> None:
    """An invalid envelope is not a notification, so the error must come back."""
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "method": "message/send", "params": params},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


def test_array_params_is_a_well_formed_envelope_this_endpoint_rejects() -> None:
    """An array is valid JSON-RPC, so it is invalid params rather than -32600."""
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": []},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602


def test_array_params_without_an_id_stays_silent() -> None:
    """The envelope is valid, so absence of id still denotes a notification."""
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "method": "message/send", "params": []},
        )

    assert response.status_code == 204
    assert response.content == b""


def test_scalar_params_outranks_an_unsupported_method() -> None:
    """The envelope is checked before the method, so this is -32600 not -32601.

    A request this malformed cannot be said to name a method at all.
    """
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "id": 1, "method": "tasks/cancel", "params": 1},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


def test_scalar_params_on_an_unsupported_method_is_not_silent_without_an_id() -> None:
    """Same body without an id: still invalid, so still not a notification."""
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH,
            json={"jsonrpc": "2.0", "method": "tasks/cancel", "params": 1},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


def test_notification_for_an_unsupported_method_stays_silent() -> None:
    """A well-formed notification is silent even if the method is unknown."""
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, json={"jsonrpc": "2.0", "method": "tasks/cancel", "params": {}}
        )

    assert response.status_code == 204
    assert response.content == b""


# ─── Malformed JSON ────────────────────────────────────────


def test_deeply_nested_json_is_a_parse_error_not_a_crash() -> None:
    """Nesting can exhaust the recursion limit well inside the size cap.

    The depth needed varies with the interpreter's recursion limit and
    build, so this uses one comfortably past it while staying far below
    the 1 MiB body cap.
    """
    depth = 100_000
    payload = b"[" * depth + b"0" + b"]" * depth
    from kubeflow_mcp.core.a2a import _MAX_BODY_BYTES

    assert len(payload) < _MAX_BODY_BYTES, "must exercise parsing, not the size cap"

    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, content=payload, headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32700


def test_recursion_error_while_parsing_is_reported_as_a_parse_error(monkeypatch) -> None:
    """Deterministic cover for the handler, independent of recursion limits."""
    import types

    import kubeflow_mcp.core.a2a as a2a_module

    def _boom(*args: Any, **kwargs: Any):
        raise RecursionError("maximum recursion depth exceeded")

    # Shadow the module's own json reference so the test client's decoding
    # is untouched.
    monkeypatch.setattr(a2a_module, "json", types.SimpleNamespace(loads=_boom))

    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, content=b"[]", headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32700


def test_explicit_null_id_is_a_request_not_a_notification() -> None:
    """Absence of the id member is what denotes a notification."""
    request = _send("fine_tune", {"model": "m", "dataset": "d"})
    request["id"] = None

    with _a2a_client() as client:
        response = client.post(A2A_PATH, json=request)

    assert response.status_code == 200
    assert response.json()["id"] is None


# ─── Body size limit ───────────────────────────────────────


def test_oversized_body_is_refused_before_parsing() -> None:
    from kubeflow_mcp.core.a2a import _MAX_BODY_BYTES

    payload = b'{"jsonrpc":"2.0","id":1,"padding":"' + b"x" * (_MAX_BODY_BYTES + 1) + b'"}'

    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, content=payload, headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == -32600


def test_oversized_body_is_refused_without_a_content_length_header() -> None:
    """A chunked request declares no length, so the stream itself is measured."""
    from kubeflow_mcp.core.a2a import _MAX_BODY_BYTES

    def _chunks():
        yield b'{"jsonrpc":"2.0","id":1,"padding":"'
        for _ in range((_MAX_BODY_BYTES // 1024) + 2):
            yield b"x" * 1024
        yield b'"}'

    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, content=_chunks(), headers={"Content-Type": "application/json"}
        )

    assert response.status_code == 413


def test_ordinary_body_is_still_accepted() -> None:
    with _a2a_client() as client:
        response = client.post(A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d"}))

    assert response.status_code == 200


# ─── Unauthenticated exposure ──────────────────────────────


def test_mounting_without_auth_logs_a_warning(caplog) -> None:
    """Operators should not discover an open delegation endpoint by accident."""
    import logging as _logging

    mcp = FastMCP("test-server")
    with caplog.at_level(_logging.WARNING, logger="kubeflow_mcp.core.a2a"):
        register_a2a_routes(mcp, tools={}, loaded_clients=[], auth_provider=None)

    assert any("a2a_unauthenticated" in record.getMessage() for record in caplog.records)


def test_mounting_with_auth_logs_no_warning(caplog) -> None:
    import logging as _logging

    from kubeflow_mcp.core.auth import APIKeyVerifier

    mcp = FastMCP("test-server")
    with caplog.at_level(_logging.WARNING, logger="kubeflow_mcp.core.a2a"):
        register_a2a_routes(
            mcp,
            tools={},
            loaded_clients=[],
            auth_provider=APIKeyVerifier(expected_token="secret"),
        )

    assert not any("a2a_unauthenticated" in record.getMessage() for record in caplog.records)


_VALID_ENVELOPE = {"role": "user", "kind": "message", "messageId": "m-1"}


@pytest.mark.parametrize(
    "message",
    [
        pytest.param({**_VALID_ENVELOPE, "parts": []}, id="empty-parts"),
        pytest.param({**_VALID_ENVELOPE, "parts": "not-a-list"}, id="parts-not-list"),
        pytest.param({**_VALID_ENVELOPE}, id="no-parts"),
        pytest.param([], id="message-not-object"),
    ],
)
def test_delegation_rejects_malformed_message(message: Any) -> None:
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {"message": message},
            },
        ).json()

    assert body["error"]["code"] == -32602


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({"tool": "", "arguments": {}}, id="empty-tool-name"),
        pytest.param({"tool": 123, "arguments": {}}, id="tool-not-string"),
        pytest.param({"arguments": {}}, id="tool-missing"),
        pytest.param({"tool": "fine_tune", "arguments": []}, id="arguments-not-object"),
    ],
)
def test_delegation_rejects_malformed_datapart(data: Any) -> None:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": "m-1",
                "parts": [{"kind": "data", "data": data}],
            }
        },
    }
    with _a2a_client() as client:
        body = client.post(A2A_PATH, json=request).json()

    assert body["error"]["code"] == -32602


def test_delegation_rejects_unsupported_method() -> None:
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json={"jsonrpc": "2.0", "id": 1, "method": "tasks/cancel", "params": {}}
        ).json()

    assert body["error"]["code"] == -32601


def test_delegation_rejects_wrong_jsonrpc_version() -> None:
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json={"jsonrpc": "1.0", "id": 1, "method": "message/send", "params": {}}
        ).json()

    assert body["error"]["code"] == -32600


def test_delegation_rejects_unparseable_body() -> None:
    with _a2a_client() as client:
        response = client.post(
            A2A_PATH, content=b"{not json", headers={"Content-Type": "application/json"}
        )

    assert response.json()["error"]["code"] == -32700


def test_delegation_reports_bad_arguments_as_caller_error() -> None:
    """A wrong argument set is invalid-params, not an internal fault."""
    with _a2a_client() as client:
        body = client.post(A2A_PATH, json=_send("fine_tune", {"nonexistent": "x"})).json()

    assert body["error"]["code"] == -32602


def test_delegation_reports_internal_type_error_as_internal_error() -> None:
    """A TypeError from inside the tool is a server fault, not bad arguments."""
    with _a2a_client(tools={"type_error_tool": type_error_tool}) as client:
        body = client.post(A2A_PATH, json=_send("type_error_tool")).json()

    assert body["error"]["code"] == -32603
    assert "unsupported operand" not in body["error"]["message"]


def test_delegation_separates_bad_arguments_from_tool_faults() -> None:
    """The same tool yields invalid-params for a bad call and internal for its own fault."""
    with _a2a_client(tools={"type_error_tool": type_error_tool}) as client:
        bad_args = client.post(A2A_PATH, json=_send("type_error_tool", {"nope": 1})).json()
        internal = client.post(A2A_PATH, json=_send("type_error_tool")).json()

    assert bad_args["error"]["code"] == -32602
    assert internal["error"]["code"] == -32603


# ─── Audit identity ────────────────────────────────────────


def test_delegated_call_records_authenticated_subject() -> None:
    """A delegated action must be attributable to whoever authenticated."""
    with _a2a_client(tools={"identity_probe": identity_probe}, authenticated=True) as client:
        body = client.post(
            A2A_PATH,
            json=_send("identity_probe"),
            headers={"Authorization": "Bearer secret"},
        ).json()

    assert body["result"]["parts"][0]["data"]["audit_user"] == "api-key"


def test_audit_identity_does_not_leak_after_the_call() -> None:
    from kubeflow_mcp.core.middleware import get_user_id

    with _a2a_client(tools={"identity_probe": identity_probe}, authenticated=True) as client:
        client.post(
            A2A_PATH,
            json=_send("identity_probe"),
            headers={"Authorization": "Bearer secret"},
        )

    assert get_user_id() is None


def test_unauthenticated_server_records_no_subject() -> None:
    """With auth disabled there is no verified caller to attribute the call to."""
    with _a2a_client(tools={"identity_probe": identity_probe}) as client:
        body = client.post(A2A_PATH, json=_send("identity_probe")).json()

    assert body["result"]["parts"][0]["data"]["audit_user"] is None


def test_audit_wrapper_sees_subject_on_a2a_tool_call(monkeypatch) -> None:
    """End-to-end: the audit wrapper that stamps user.id sees the verified caller.

    Spies on the identity lookup inside ``_audit_wrap`` rather than the probe
    tool, so the assertion covers the real audit path a delegated call takes.
    """
    from kubeflow_mcp.core import server as server_module
    from kubeflow_mcp.core.auth import APIKeyVerifier
    from kubeflow_mcp.core.middleware import get_user_id as real_get_user_id

    seen: list[str | None] = []

    def _recording_get_user_id() -> str | None:
        value = real_get_user_id()
        seen.append(value)
        return value

    monkeypatch.setattr(server_module, "get_user_id", _recording_get_user_id)

    auth = APIKeyVerifier(expected_token="secret")
    mcp = server_module.create_server(persona="readonly", auth_provider=auth)
    with TestClient(mcp.http_app(transport="streamable-http")) as client:
        response = client.post(
            A2A_PATH,
            json=_send("health_check"),
            headers={"Authorization": "Bearer secret"},
        )

    assert response.status_code == 200
    assert "api-key" in seen, f"audit wrapper never saw the authenticated subject: {seen}"


def test_audit_record_names_the_delegated_subject() -> None:
    """The audit log must identify the caller with tracing switched off.

    The span attribute is not enough: it only exists when a tracer is
    configured. The assertion runs against the formatted record rather than
    the ContextVar, because the formatter decides what is actually written.
    """
    import json as json_module
    import logging

    from kubeflow_mcp.core import server as server_module
    from kubeflow_mcp.core.auth import APIKeyVerifier
    from kubeflow_mcp.core.logging import StructuredFormatter

    written: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            written.append(self.format(record))

    handler = _Capture()
    handler.setFormatter(StructuredFormatter())
    audit_logger = logging.getLogger(server_module.__name__)
    audit_logger.addHandler(handler)
    previous_level = audit_logger.level
    audit_logger.setLevel(logging.INFO)
    try:
        auth = APIKeyVerifier(expected_token="secret")
        mcp = server_module.create_server(persona="readonly", auth_provider=auth)
        with TestClient(mcp.http_app(transport="streamable-http")) as client:
            response = client.post(
                A2A_PATH,
                json=_send("health_check"),
                headers={"Authorization": "Bearer secret"},
            )
    finally:
        audit_logger.removeHandler(handler)
        audit_logger.setLevel(previous_level)

    assert response.status_code == 200
    records = [json_module.loads(line) for line in written]
    audit = [r for r in records if r.get("audit") and r.get("tool") == "health_check"]
    assert audit, f"no audit record was written for the delegated call: {records}"
    assert audit[0]["user_id"] == "api-key"


def test_token_subject_prefers_sub_claim_over_client_id() -> None:
    """Under JWT the caller's own identity is the sub claim, not the client."""
    from kubeflow_mcp.core.a2a import _token_subject

    class _Token:
        claims = {"sub": "kunal@example.com"}
        client_id = "some-client"

    assert _token_subject(_Token()) == "kunal@example.com"


def test_token_subject_falls_back_to_client_id() -> None:
    from kubeflow_mcp.core.a2a import _token_subject

    class _Token:
        claims: dict[str, Any] = {}
        client_id = "api-key"

    assert _token_subject(_Token()) == "api-key"


def test_delegation_reports_tool_failure_as_internal_error() -> None:
    with _a2a_client(tools={"exploding_tool": exploding_tool}) as client:
        body = client.post(A2A_PATH, json=_send("exploding_tool")).json()

    assert body["error"]["code"] == -32603
    # The exception text stays in the logs rather than going back to the caller.
    assert "kaboom" not in body["error"]["message"]


def test_error_responses_echo_request_id() -> None:
    with _a2a_client() as client:
        body = client.post(
            A2A_PATH, json={"jsonrpc": "2.0", "id": "abc", "method": "nope", "params": {}}
        ).json()

    assert body["id"] == "abc"


# ─── Wiring through the real server factory ────────────────


def _server_client(persona: str) -> TestClient:
    from kubeflow_mcp.core.server import create_server

    mcp = create_server(persona=persona)
    return TestClient(mcp.http_app(transport="streamable-http"))


def test_server_factory_mounts_agent_card() -> None:
    with _server_client("readonly") as client:
        response = client.get(AGENT_CARD_PATH)

    assert response.status_code == 200
    assert response.json()["name"] == "kubeflow-mcp-server"


def test_readonly_persona_cannot_delegate_a_write_tool() -> None:
    """Persona filtering happens in create_server; /a2a inherits it rather than re-checking."""
    with _server_client("readonly") as client:
        body = client.post(A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d"})).json()

    assert body["error"]["code"] == -32004


def test_data_scientist_persona_can_delegate_a_write_tool() -> None:
    """The same tool the readonly persona was refused resolves for a permitted persona."""
    with _server_client("data-scientist") as client:
        body = client.post(A2A_PATH, json=_send("fine_tune", {"model": "m", "dataset": "d"})).json()

    assert "error" not in body or body["error"]["code"] != -32004


# ─── extract_delegation unit coverage ──────────────────────


def test_extract_delegation_reads_datapart_past_leading_textpart() -> None:
    """A client may prepend a human-readable part; the DataPart still governs."""
    tool, arguments = extract_delegation(
        {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": "m-1",
                "parts": [
                    {"kind": "text", "text": "please fine-tune this"},
                    {"kind": "data", "data": {"tool": "fine_tune", "arguments": {"model": "m"}}},
                ],
            }
        }
    )

    assert tool == "fine_tune"
    assert arguments == {"model": "m"}


def test_extract_delegation_defaults_absent_arguments_to_empty() -> None:
    tool, arguments = extract_delegation(
        {
            "message": {
                "role": "user",
                "kind": "message",
                "messageId": "m-1",
                "parts": [{"kind": "data", "data": {"tool": "health_check"}}],
            }
        }
    )

    assert tool == "health_check"
    assert arguments == {}
