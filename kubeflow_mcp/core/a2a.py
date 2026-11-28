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

"""A2A Agent Card and task delegation endpoint.

MCP is the vertical interface — an agent reaching down to tools. A2A is the
horizontal one — an orchestrator (LangGraph, ADK, Strands) delegating a unit
of work to this server as a peer. This module adds the horizontal half:

- ``/.well-known/agent-card.json`` — unauthenticated discovery.
- ``/a2a`` — authenticated JSON-RPC 2.0 delegation.

Four design decisions worth stating, because each one is a place this could
have gone wrong:

**Structured payloads, not natural language.** Delegation carries an explicit
``{"tool": ..., "arguments": {...}}``, the same shape as an MCP tool call. The
orchestrator already has a planner; asking this server to re-derive intent
from prose would duplicate that badly and make the mapping from request to
side effect impossible to audit. The payload rides in an A2A ``DataPart``,
which is exactly the part type the spec provides for structured JSON, so the
envelope stays standard while the contents stay unambiguous.

**The confirm gate is the caller's to satisfy.** Mutating tools take
``confirmed`` and return a preview until it is set. Arguments are passed
through untouched, so a delegated call defaults to a preview exactly like a
direct one. Forcing ``confirmed=True`` here would let any authenticated
caller submit a training job in one hop, which is precisely the gate's job to
prevent.

**Persona gating is inherited, not re-implemented.** The endpoint is handed
the same filtered, audit-wrapped callables that were registered as MCP tools,
after persona, policy, and read-only filtering have all run. A tool the
persona cannot reach is not in the map, so it cannot be delegated. There is
no second copy of the access rules to drift.

**The Agent Card describes capabilities, not the tool surface.** It is served
without auth, so it advertises what this server does ("fine-tuning", "job
monitoring") rather than enumerating tool names and schemas. The concrete
surface stays behind auth on ``/a2a`` and behind ``tools/list`` on MCP, where
the caller's identity is known.

Delegation is stateless: ``message/send`` runs the tool and returns its result
inline. No task store, no SSE. That keeps the endpoint horizontally scalable,
and streaming can be added later for a consumer that actually needs it.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import uuid
from collections.abc import Callable, Collection, Mapping
from typing import Any

from fastmcp import FastMCP
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from kubeflow_mcp import __version__
from kubeflow_mcp.core.middleware import audit_identity

logger = logging.getLogger(__name__)

AGENT_CARD_PATH = "/.well-known/agent-card.json"
A2A_PATH = "/a2a"

# Revision of the A2A specification this implementation was written against.
A2A_PROTOCOL_VERSION = "0.3.0"

# Upper bound on a delegation request body. A delegation carries a tool name
# and its arguments, so this is far above any legitimate payload while still
# bounding what an unauthenticated caller can make the server hold in memory.
_MAX_BODY_BYTES = 1 * 1024 * 1024

# "message/send" is the standard A2A method. "tasks/send" is the older name,
# accepted so clients written against the earlier revision keep working.
_SEND_METHODS = frozenset({"message/send", "tasks/send"})

# JSON-RPC 2.0 reserved codes.
_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603
# A2A-defined: the request was understood but this agent will not serve it.
_UNSUPPORTED_OPERATION = -32004

_CARD_HEADERS = {
    "Cache-Control": "public, max-age=3600",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET",
    "Access-Control-Allow-Headers": "Content-Type",
}


def _error(
    code: int,
    message: str,
    msg_id: Any = None,
    *,
    status_code: int = 200,
) -> JSONResponse:
    """Build a JSON-RPC error response.

    JSON-RPC carries application-level failures in the body with HTTP 200;
    reserving non-200 for transport and auth failures keeps the two layers
    from being confused by intermediaries.
    """
    return JSONResponse(
        {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": msg_id},
        status_code=status_code,
    )


class _PayloadTooLarge(Exception):
    """Raised when a request body exceeds the delegation size limit."""


async def _read_body(request: Request) -> bytes:
    """Read the request body, refusing an oversized one before parsing.

    ``request.json()`` buffers the whole body first, so a large payload is
    already resident before any limit could be applied. Content-Length is
    checked to reject early where it is present, and the stream is measured
    as it arrives because a chunked request does not declare a length.
    """
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > _MAX_BODY_BYTES:
                raise _PayloadTooLarge
        except ValueError:
            # An unparseable header proves nothing; the stream guard below
            # still bounds what is read.
            pass

    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > _MAX_BODY_BYTES:
            raise _PayloadTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _safe_id(body: Any) -> Any:
    """Extract the JSON-RPC id defensively.

    The id is echoed in error responses, including errors about the request
    being malformed, so reading it must not itself raise on a non-object body.

    JSON-RPC allows a String, a Number or Null as the id, and the client
    correlates the response by it. Dropping a numeric id to None would leave
    a valid delegation with an uncorrelatable reply, so floats are kept too.
    A bool is an int in Python but is not a JSON Number, so it is rejected.
    """
    if not isinstance(body, Mapping):
        return None

    msg_id = body.get("id")
    if msg_id is None or isinstance(msg_id, str):
        return msg_id
    if isinstance(msg_id, bool):
        return None
    if isinstance(msg_id, int):
        return msg_id
    if isinstance(msg_id, float) and math.isfinite(msg_id):
        return msg_id
    return None


def _mistyped_boolean_arguments(
    signature: inspect.Signature, arguments: Mapping[str, Any]
) -> list[str]:
    """Return the names of boolean parameters given a non-boolean value.

    Annotations may be real types or strings, depending on whether the
    defining module uses postponed evaluation, so both forms are matched.
    """
    offenders: list[str] = []
    for name, value in arguments.items():
        parameter = signature.parameters.get(name)
        if parameter is None:
            continue
        annotation = parameter.annotation
        is_bool_param = annotation is bool or annotation == "bool"
        if is_bool_param and not isinstance(value, bool):
            offenders.append(name)
    return offenders


def _is_notification(body: Any) -> bool:
    """Report whether the body is a JSON-RPC notification.

    Absence of the id member denotes a notification only on an otherwise
    well-formed Request object. A malformed body such as ``{}`` also has no
    id, and silently discarding it would hide the invalid-request error the
    caller needs, so the envelope is checked first. A valid notification
    stays silent even when it names a method this server does not serve.
    """
    if not isinstance(body, Mapping) or "id" in body:
        return False
    if body.get("jsonrpc") != "2.0" or not isinstance(body.get("method"), str):
        return False
    # params is optional, but the spec allows only a structured value for it,
    # so a scalar makes the whole envelope invalid rather than a notification.
    return "params" not in body or _is_structured(body["params"])


def _is_structured(value: Any) -> bool:
    """Report whether a JSON-RPC params member has a permitted shape.

    The specification allows params to be omitted, or to carry an object or
    an array. Anything else (a number, a string, a boolean, null) makes the
    request invalid, separate from whether this endpoint can use it.
    """
    return isinstance(value, (Mapping, list))


def build_skills(
    loaded_clients: list[str],
    loaded_modules: Mapping[str, Any] | None = None,
    available_tools: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """Build the card's skill list from the loaded client modules.

    Each client module owns its own ``A2A_SKILLS``, the same way it owns
    ``CLIENT_RESOURCES`` and ``CLIENT_TOOL_DESCRIPTIONS``. Core keeps no
    defaults, so a client that serves no tools contributes no skills.

    A skill is listed only when at least one of the tools behind it survives
    this server's persona and policy filtering. The persona is fixed for the
    whole server rather than per caller, so filtering here reveals nothing
    about any individual caller, and it stops the card advertising a
    capability that ``/a2a`` would then refuse.

    Each skill's backing tools are declared in a private ``_tools`` key.
    Every underscore-prefixed key is stripped before the skill reaches the
    card, so tool names stay off a document served without auth.
    """
    skills: list[dict[str, Any]] = []
    for client in loaded_clients:
        module = (loaded_modules or {}).get(client)
        if module is None:
            continue
        for skill in getattr(module, "A2A_SKILLS", ()) or ():
            backing = skill.get("_tools") or ()
            if available_tools is not None and backing:
                if not any(tool in available_tools for tool in backing):
                    continue
            skills.append({k: v for k, v in skill.items() if not k.startswith("_")})
    return skills


def build_agent_card(
    *,
    url: str,
    loaded_clients: list[str],
    loaded_modules: Mapping[str, Any] | None = None,
    available_tools: Collection[str] | None = None,
    auth_required: bool = False,
) -> dict[str, Any]:
    """Build the A2A Agent Card.

    Args:
        url: Absolute URL of the ``/a2a`` endpoint. Orchestrators use this to
            call the agent, so it must be absolute rather than a path.
        loaded_clients: Client modules loaded by the server.
        loaded_modules: Imported client modules, consulted for ``A2A_SKILLS``.
        available_tools: Tool names this server will actually serve, used to
            drop skills it would refuse. None lists every declared skill.
        auth_required: Whether ``/a2a`` enforces a bearer token, which decides
            if the card advertises a security scheme.

    Returns:
        A schema-complete Agent Card.
    """
    card: dict[str, Any] = {
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "name": "kubeflow-mcp-server",
        "description": (
            "Kubeflow training agent. Delegates model fine-tuning, distributed "
            "training, and job monitoring to a Kubeflow cluster."
        ),
        "url": url,
        "version": __version__,
        "provider": {
            "organization": "Kubeflow",
            "url": "https://github.com/kubeflow/mcp-server",
        },
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": build_skills(loaded_clients, loaded_modules, available_tools),
    }

    if auth_required:
        card["securitySchemes"] = {"bearerAuth": {"type": "http", "scheme": "bearer"}}
        card["security"] = [{"bearerAuth": []}]

    return card


def extract_delegation(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Pull the tool name and arguments out of A2A ``message/send`` params.

    The payload is expected in a ``DataPart``::

        {"message": {"role": "user", "parts": [
            {"kind": "data", "data": {"tool": "fine_tune", "arguments": {...}}}
        ]}}

    The Message envelope is validated before any part is read. The A2A v0.3
    Message schema requires ``role`` and ``messageId``, and a delegation is a
    client turn, so a message with ``role: agent`` or no id is rejected rather
    than executed.

    Raises:
        ValueError: With a caller-facing message when the shape is wrong. The
            caller sees invalid-params rather than a 500.
    """
    message = params.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("params.message must be an object")

    kind = message.get("kind")
    if kind is not None and kind != "message":
        raise ValueError('params.message.kind must be "message"')

    role = message.get("role")
    if role != "user":
        raise ValueError(
            f'params.message.role must be "user". A delegation is a client turn; got {role!r}.'
        )

    message_id = message.get("messageId")
    if not isinstance(message_id, str) or not message_id:
        raise ValueError("params.message.messageId must be a non-empty string")

    parts = message.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("params.message.parts must be a non-empty array")

    for part in parts:
        if not isinstance(part, Mapping):
            continue
        if part.get("kind") != "data":
            continue
        data = part.get("data")
        if not isinstance(data, Mapping):
            raise ValueError("DataPart.data must be an object")

        tool = data.get("tool")
        if not isinstance(tool, str) or not tool:
            raise ValueError("DataPart.data.tool must be a non-empty string")

        arguments = data.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise ValueError("DataPart.data.arguments must be an object")

        return tool, dict(arguments)

    raise ValueError(
        "No DataPart found in params.message.parts. Delegation requires a part with "
        'kind="data" carrying {"tool": ..., "arguments": {...}}. '
        "Natural-language TextParts are not interpreted by this agent."
    )


def _token_subject(access_token: Any) -> str | None:
    """Derive the audit subject from a verified token.

    Prefers the ``sub`` claim, which is the caller's own identity under JWT
    auth. Falls back to ``client_id``, which is all a shared API key can say
    about who is calling.
    """
    claims = getattr(access_token, "claims", None)
    if isinstance(claims, Mapping):
        subject = claims.get("sub")
        if subject:
            return str(subject)

    client_id = getattr(access_token, "client_id", None)
    return str(client_id) if client_id else None


async def _authenticate(request: Request, auth_provider: Any) -> tuple[bool, str | None]:
    """Verify the bearer token on a delegation request.

    ``custom_route`` handlers sit outside FastMCP's MCP-level auth, so the
    check is made here explicitly rather than assumed.

    Returns:
        Whether the caller is authorized, and the subject to attribute the
        delegated call to. The subject is carried into the audit context so a
        delegated action is recorded against whoever authenticated, not
        anonymously.
    """
    if auth_provider is None:
        return True, None

    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return False, None

    try:
        access_token = await auth_provider.verify_token(token)
    except Exception:
        logger.warning("a2a_token_verification_failed", exc_info=True)
        return False, None

    if access_token is None:
        return False, None

    return True, _token_subject(access_token)


async def _dispatch(
    body: Any,
    tool_map: Mapping[str, Callable[..., Any]],
    subject: str | None,
) -> Response:  # noqa: C901
    # A JSON-RPC request is an object. Arrays, null, and scalars are
    # rejected here so that reading fields below cannot raise.
    if not isinstance(body, Mapping):
        return _error(_INVALID_REQUEST, "Request must be a JSON object")

    msg_id = _safe_id(body)

    if body.get("jsonrpc") != "2.0":
        return _error(_INVALID_REQUEST, 'Missing or invalid "jsonrpc": must be "2.0"', msg_id)

    method = body.get("method")
    if not isinstance(method, str):
        return _error(_INVALID_REQUEST, "Method must be a string", msg_id)
    # A scalar params member is a malformed envelope, which the spec reports
    # as an invalid request. The whole envelope is checked before the method
    # is looked up, so a malformed request naming an unsupported method is
    # reported as invalid rather than as method-not-found.
    params = body.get("params", {})
    if "params" in body and not _is_structured(params):
        return _error(_INVALID_REQUEST, "params must be an object or an array", msg_id)

    if method not in _SEND_METHODS:
        return _error(
            _METHOD_NOT_FOUND,
            f"Method not found: {method}. Supported: {', '.join(sorted(_SEND_METHODS))}",
            msg_id,
        )

    # An array is a well-formed envelope that this endpoint cannot use, which
    # is invalid params rather than an invalid request.
    if not isinstance(params, Mapping):
        return _error(_INVALID_PARAMS, "params must be an object", msg_id)

    try:
        tool_name, arguments = extract_delegation(params)
    except ValueError as exc:
        return _error(_INVALID_PARAMS, str(exc), msg_id)

    tool_func = tool_map.get(tool_name)
    if tool_func is None:
        # The tool is absent because it does not exist or because the
        # active persona cannot reach it; both are refusals to serve.
        return _error(
            _UNSUPPORTED_OPERATION,
            f"Tool '{tool_name}' is not available to this agent.",
            msg_id,
        )

    # Validate the arguments against the tool's signature *before* calling
    # it. Binding here is the only place a TypeError means "the caller sent
    # the wrong arguments"; once the tool is running, a TypeError is a
    # fault inside the tool or the SDK and must not be reported to the
    # caller as invalid-params.
    try:
        signature = inspect.signature(tool_func)
        signature.bind(**arguments)
    except TypeError as exc:
        return _error(_INVALID_PARAMS, f"Invalid arguments for '{tool_name}': {exc}", msg_id)

    # Binding checks argument placement, not types, so a boolean parameter
    # will happily accept a string. That matters most for the confirm gate:
    # "confirmed": "false" is a non-empty string, which is truthy, so a
    # mutating tool would submit instead of returning its preview.
    mistyped = _mistyped_boolean_arguments(signature, arguments)
    if mistyped:
        return _error(
            _INVALID_PARAMS,
            f"Invalid arguments for '{tool_name}': "
            + ", ".join(f"{name} must be a boolean" for name in mistyped),
            msg_id,
        )

    try:
        # Tools are synchronous; run off the event loop so one delegated
        # call cannot stall the server for everyone else. The verified
        # subject is bound for the duration so the audit log records who
        # the delegated call was made by.
        with audit_identity(subject):
            result = await run_in_threadpool(lambda: tool_func(**arguments))
    except Exception:
        logger.error("a2a_delegation_failed", extra={"tool": tool_name}, exc_info=True)
        return _error(_INTERNAL_ERROR, f"Tool '{tool_name}' failed", msg_id)

    # Stateless: the result comes back inline on the response. There is no
    # task store to poll and no stream to subscribe to.
    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "result": {
                "kind": "message",
                "role": "agent",
                "messageId": uuid.uuid4().hex,
                "parts": [{"kind": "data", "data": result}],
            },
            "id": msg_id,
        }
    )


def register_a2a_routes(
    mcp: FastMCP,
    *,
    tools: Mapping[str, Callable[..., Any]] | None = None,
    loaded_clients: list[str] | None = None,
    loaded_modules: Mapping[str, Any] | None = None,
    auth_provider: Any = None,
) -> None:
    """Register the Agent Card and delegation endpoint on the HTTP app.

    Args:
        mcp: The FastMCP server to mount routes on.
        tools: Name to callable map of tools this server exposes, already
            filtered by persona and policy and already audit-wrapped. The map
            *is* the authorization boundary for delegation.
        loaded_clients: Client module names, used to describe capabilities.
        loaded_modules: Imported client modules, consulted for ``A2A_SKILLS``.
        auth_provider: FastMCP token verifier, or None when auth is disabled.
    """
    tool_map: Mapping[str, Callable[..., Any]] = tools or {}
    clients = loaded_clients or []
    auth_required = auth_provider is not None

    if not auth_required:
        # The MCP endpoint already warns when it is unauthenticated, but
        # delegation is worth calling out separately: any caller who can reach
        # the port can run any tool the persona allows, with no credential and
        # no identity in the audit trail.
        logger.warning(
            "a2a_unauthenticated: %s accepts delegated tool calls from any caller. "
            "Configure --auth-token or JWT verification before exposing this server.",
            A2A_PATH,
        )

    @mcp.custom_route(AGENT_CARD_PATH, methods=["GET"], include_in_schema=False)
    async def agent_card(request: Request) -> Response:
        base = str(request.base_url).rstrip("/")
        card = build_agent_card(
            url=f"{base}{A2A_PATH}",
            loaded_clients=clients,
            loaded_modules=loaded_modules,
            available_tools=set(tool_map),
            auth_required=auth_required,
        )
        return JSONResponse(card, headers=dict(_CARD_HEADERS))

    @mcp.custom_route(A2A_PATH, methods=["POST"], include_in_schema=False)
    async def a2a_endpoint(request: Request) -> Response:
        authorized, subject = await _authenticate(request, auth_provider)
        if not authorized:
            return JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            raw = await _read_body(request)
        except _PayloadTooLarge:
            return _error(
                _INVALID_REQUEST,
                f"Request body exceeds the {_MAX_BODY_BYTES} byte limit",
                status_code=413,
            )

        try:
            body = json.loads(raw)
        except ValueError:
            return _error(_PARSE_ERROR, "Invalid JSON payload")
        except RecursionError:
            # Deeply nested JSON exhausts the interpreter's recursion limit
            # well inside the size cap. That is still a payload this server
            # cannot parse, so it belongs on the JSON-RPC error path rather
            # than escaping as a 500.
            logger.warning("a2a_parse_recursion_limit")
            return _error(_PARSE_ERROR, "Invalid JSON payload: nesting too deep")

        # The caller has said it wants no reply, so a notification is
        # processed and its response dropped.
        notification = _is_notification(body)

        response = await _dispatch(body, tool_map, subject)
        if notification:
            return Response(status_code=204)
        return response
