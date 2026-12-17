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

"""MCP server factory with dynamic client loading.

Designed for extensibility:
- Phase 1: trainer only
- Phase 2+: Contributors add optimizer, hub
"""

import functools
import importlib
import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP

from kubeflow_mcp import __version__
from kubeflow_mcp.common.constants import (
    KUBEFLOW_SDK_VERSION_SPEC,
    KUBEFLOW_TRAINER_VERSION_SPEC,
    KUBERNETES_VERSION_LABEL,
    TOOL_NEXT_HINTS,
    TOOL_TO_PHASE,
    ErrorCode,
    record_tool_result,
)
from kubeflow_mcp.core.confirmation import (
    ConfirmationMode,
    confirm_call,
    is_gated,
    is_input_required,
    validate_mode,
)
from kubeflow_mcp.core.dynamic_tools import get_mode_tools, init_dynamic_tools
from kubeflow_mcp.core.health import (
    HEALTH_TOOL_ANNOTATIONS,
    HEALTH_TOOL_DESCRIPTIONS,
    HEALTH_TOOLS,
)
from kubeflow_mcp.core.http_edge import register_probe_routes
from kubeflow_mcp.core.logging import with_correlation_id
from kubeflow_mcp.core.middleware import get_mcp_request_id, get_user_id
from kubeflow_mcp.core.policy import (
    apply_policy_filters,
    get_allowed_tools,
    get_effective_persona,
    is_read_only,
)
from kubeflow_mcp.core.resilience import RateLimiter, get_breaker
from kubeflow_mcp.core.resources import register_resources
from kubeflow_mcp.core.security import mask_sensitive_data
from kubeflow_mcp.core.telemetry import get_tracer

try:
    from opentelemetry.trace import SpanKind
    from opentelemetry.trace import Status as _Status
    from opentelemetry.trace import StatusCode as _StatusCode
except ImportError:  # pragma: no cover
    SpanKind = None  # type: ignore[assignment,misc]
    _Status = None  # type: ignore[assignment,misc]
    _StatusCode = None  # type: ignore[assignment,misc]

# MCP protocol version from the SDK (used as span attribute)
try:
    from mcp.types import LATEST_PROTOCOL_VERSION as _MCP_PROTOCOL_VERSION
except ImportError:  # pragma: no cover
    _MCP_PROTOCOL_VERSION = None

logger = logging.getLogger(__name__)

_rate_limiter: RateLimiter | None = None


def configure_resilience(
    rate_limit: float = 10.0,
    rate_capacity: float = 20.0,
) -> None:
    """Initialize the global rate limiter from config. Called once at startup."""
    global _rate_limiter
    _rate_limiter = RateLimiter(rate=rate_limit, capacity=rate_capacity)


def _is_blocked(result: dict[str, Any]) -> bool:
    """Report whether a successful response still carries blocking findings.

    ``pre_flight`` and ``check_compatibility`` report their verdict inside
    ``data`` while the envelope stays successful, so the error check in
    ``_inject_meta`` cannot see it. Advancing the agent in that state would
    contradict the blockers the tool just reported.
    """
    data = result.get("data")
    if not isinstance(data, dict):
        return False
    if data.get("reached") is False or data.get("packages_error"):
        return True
    scopes = [data]
    nested = data.get("compatibility")  # pre_flight nests the compatibility report
    if isinstance(nested, dict):
        scopes.append(nested)
    return any(scope.get("compatible") is False or scope.get("blockers") for scope in scopes)


_LEGACY_PREVIEW_TOOLS = frozenset({"create_runtime", "patch_runtime", "delete_runtime"})


def _is_preview(result: dict[str, Any], tool_name: str) -> bool:
    """Report whether a response is a confirm-gate preview rather than an executed action.

    ``PreviewResponse`` sets ``status="preview"``. The trainer runtime tools still
    use the legacy ``data.action="preview"`` shape (see docs/CONVENTIONS.md), so
    that shape only counts for those tools. Any other tool is free to return an
    ``action`` field of its own without losing its hint.
    """
    if result.get("status") == "preview":
        return True
    if tool_name not in _LEGACY_PREVIEW_TOOLS:
        return False
    data = result.get("data")
    return isinstance(data, dict) and data.get("action") == "preview"


def _inject_meta(result: Any, tool_name: str) -> Any:
    """Inject _meta (phase + next hint) into successful tool responses.

    Provides workflow guidance for clients that don't consume server
    instructions or MCP resources (e.g. Ollama, custom agents). The ``next``
    hint is withheld when the response reports blockers, so the guidance cannot
    tell the agent to advance past an environment that is not ready. It is also
    withheld for confirm-gate previews: the hints describe the step after the
    action ran, and a preview has not run anything yet.
    """
    if not isinstance(result, dict):
        return result
    if "error" in result or "error_code" in result:
        return result
    phase = TOOL_TO_PHASE.get(tool_name)
    withheld = _is_blocked(result) or _is_preview(result, tool_name)
    hint = None if withheld else TOOL_NEXT_HINTS.get(tool_name)
    if phase or hint:
        meta: dict[str, str] = {}
        if phase:
            meta["phase"] = phase
        if hint:
            meta["next"] = hint
        result["_meta"] = meta
    return result


def _ask_then_call(tool_func: Callable[..., Any], mode: ConfirmationMode, /, **kwargs: Any) -> Any:
    """Call a gated tool through ``confirm_call``, which asks the user before a confirmed call."""
    return confirm_call(tool_func.__name__, kwargs, lambda args: tool_func(**args), mode)


def _audit_wrap(
    tool_func: Callable[..., Any],
    *,
    is_dynamic_execute_tool: bool = False,
    confirmation: ConfirmationMode = "off",
) -> Callable[..., Any]:
    """Wrap a tool function with rate limiting, circuit breaking, audit logging, and response metadata.

    ``confirmation`` is the human-confirmation mode (``core/confirmation.py``). It
    applies to gated tools here; ``execute_tool`` applies it to the tool it proxies.
    """
    tracer = get_tracer("kubeflow_mcp.tools")
    # Chosen once per tool: with confirmation off, or for a tool without the gate, the
    # tool is called directly, as before.
    ask_user = confirmation != "off" and not is_dynamic_execute_tool and is_gated(tool_func)
    call = functools.partial(_ask_then_call, tool_func, confirmation) if ask_user else tool_func

    @functools.wraps(tool_func)
    def wrapper(**kwargs):
        tool_name = tool_func.__name__
        cid = with_correlation_id()
        persona = get_effective_persona()
        start = time.monotonic()

        # FastMCP already opens the SERVER span "tools/call <tool>" and parents it on
        # the traceparent from the request _meta. This span is an INTERNAL child for
        # the tool execution itself, so a call no longer shows two identical spans.
        span_kwargs: dict[str, Any] = {}
        if SpanKind is not None:
            span_kwargs["kind"] = SpanKind.INTERNAL

        with tracer.start_as_current_span(f"execute_tool {tool_name}", **span_kwargs) as span:
            # OTel MCP semantic conventions (Development status)
            # https://opentelemetry.io/docs/specs/semconv/gen-ai/mcp/
            span.set_attribute("mcp.method.name", "tools/call")
            span.set_attribute("gen_ai.tool.name", tool_name)
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            if _MCP_PROTOCOL_VERSION:
                span.set_attribute("mcp.protocol.version", _MCP_PROTOCOL_VERSION)

            # MCP request context (populated via AuditIdentityMiddleware ContextVars)
            request_id = get_mcp_request_id()
            if request_id:
                span.set_attribute("mcp.request.id", request_id)
            user_id = get_user_id()
            if user_id:
                span.set_attribute("user.id", user_id)

            # Custom Kubeflow enrichment
            span.set_attribute("kubeflow.persona", persona)
            span.set_attribute("correlation_id", cid)
            masked = mask_sensitive_data(kwargs) if kwargs else {}
            span.set_attribute(
                "tool.args_preview",
                json.dumps(masked, default=str)[:300],
            )

            if _rate_limiter is not None and not _rate_limiter.acquire():
                duration_ms = int((time.monotonic() - start) * 1000)
                span.set_attribute("tool.success", False)
                span.set_attribute("tool.duration_ms", duration_ms)
                logger.warning("rate_limited", extra={"tool": tool_name})
                return {
                    "error": "Rate limit exceeded. Retry after a brief pause.",
                    "error_code": ErrorCode.RATE_LIMITED,
                }

            # In dynamic modes, execute_tool delegates to target tools that manage
            # their own per-tool circuit breakers. Bypass the outer breaker to prevent
            # failures in one tool from tripping the circuit for unrelated tools.
            breaker = None if is_dynamic_execute_tool else get_breaker(tool_name)
            generation = breaker.acquire() if breaker is not None else None
            if breaker is not None and generation is None:
                duration_ms = int((time.monotonic() - start) * 1000)
                span.set_attribute("tool.success", False)
                span.set_attribute("tool.duration_ms", duration_ms)
                logger.warning("circuit_open", extra={"tool": tool_name})
                return {
                    "error": f"Circuit breaker open for '{tool_name}' — K8s API may be degraded. Retries automatically after recovery timeout.",
                    "error_code": ErrorCode.CIRCUIT_OPEN,
                }

            try:
                result = call(**kwargs)
                duration_ms = int((time.monotonic() - start) * 1000)
                if is_input_required(result):
                    # The user has not answered yet and nothing ran, so the call says
                    # nothing about backend health. The client retries it with the answer.
                    if breaker is not None:
                        breaker.release(generation)
                    span.set_attribute("tool.duration_ms", duration_ms)
                    logger.info(
                        "tool_call_needs_confirmation",
                        extra={
                            "audit": True,
                            "correlation_id": cid,
                            "tool": tool_name,
                            "parameters": masked,
                            "duration_ms": duration_ms,
                        },
                    )
                    return result
                is_success = (
                    record_tool_result(breaker, result, generation)
                    if breaker is not None
                    else (
                        "error_code" not in result and "error" not in result
                        if isinstance(result, dict)
                        else True
                    )
                )
                span.set_attribute("tool.success", is_success)
                span.set_attribute("tool.duration_ms", duration_ms)

                logger.info(
                    "tool_call",
                    extra={
                        "audit": True,
                        "correlation_id": cid,
                        "tool": tool_name,
                        "parameters": masked,
                        "success": is_success,
                        "duration_ms": duration_ms,
                    },
                )
                # In dynamic modes, execute_tool proxies calls to target tools.
                # Inject metadata using the delegated tool's phase and next hints.
                target_tool = (
                    kwargs["tool_name"]
                    if is_dynamic_execute_tool and isinstance(kwargs.get("tool_name"), str)
                    else tool_name
                )
                return _inject_meta(result, target_tool)
            except Exception as exc:
                duration_ms = int((time.monotonic() - start) * 1000)
                if breaker is not None:
                    breaker.record_failure(generation)
                span.set_attribute("tool.success", False)
                span.set_attribute("tool.duration_ms", duration_ms)
                span.set_attribute("error.type", type(exc).__qualname__)
                if _StatusCode is not None:
                    span.set_status(_Status(_StatusCode.ERROR, str(exc)))
                logger.error(
                    "tool_call_failed",
                    extra={
                        "audit": True,
                        "correlation_id": cid,
                        "tool": tool_name,
                        "parameters": masked,
                        "success": False,
                        "duration_ms": duration_ms,
                    },
                    exc_info=True,
                )
                raise

    return wrapper


CLIENT_MODULES = {
    "trainer": "kubeflow_mcp.trainer",
    "optimizer": "kubeflow_mcp.optimizer",
    "hub": "kubeflow_mcp.hub",
    "spark": "kubeflow_mcp.spark",
    "pipelines": "kubeflow_mcp.pipelines",
}

_GLOBAL_HEADER = f"""\
Kubeflow MCP Server - AI Model Training on Kubernetes

PREREQUISITES:
- Kubeflow Trainer {KUBEFLOW_TRAINER_VERSION_SPEC} installed (TrainJob CRD must exist)
- Kubeflow SDK {KUBEFLOW_SDK_VERSION_SPEC} (bundled with MCP server)
- Kubernetes {KUBERNETES_VERSION_LABEL}
- Any platform: vanilla K8s, Kind, Minikube, OpenShift, EKS, GKE

CRITICAL WORKFLOW - Follow these steps IN ORDER:
1. PLANNING -> 2. DISCOVERY -> 3. TRAINING -> 4. MONITORING

IMPORTANT:
- ALWAYS preview before submitting (confirmed=False first)
- Use get_training_events() to debug stuck/failed jobs
"""

# In progressive and semantic mode only the meta-tools are registered, so the tool
# calls named in the instructions have to go through them.
_DYNAMIC_MODE_TOOL_ACCESS = {
    "progressive": """\
TOOL ACCESS (progressive mode):
- The tool calls named in these instructions are not registered directly.
  list_tools() shows the categories and list_tools("<category>") the tools in one;
  read their parameters with describe_tools([...]), then run them with
  execute_tool(tool_name, {args}).
- e.g. pre_flight(model="...") means execute_tool("pre_flight", {"model": "..."}).
""",
    "semantic": """\
TOOL ACCESS (semantic mode):
- The tool calls named in these instructions are not registered directly. Find them
  with find_tools("what you want to do"), then run them with
  execute_tool(tool_name, {args}).
- e.g. pre_flight(model="...") means execute_tool("pre_flight", {"model": "..."}).
""",
}


def _derive_tier(full_text: str, tier: str, allowed: set[str] | None = None) -> str:
    """Derive compact/minimal instruction content from full tier.

    ``allowed`` limits the minimal tier's tool list to the persona's tools
    (``None`` means unrestricted).
    """
    if tier == "full":
        return full_text
    if tier == "compact":
        return "\n".join(
            line for line in full_text.splitlines() if line.strip() and "trainer://" not in line
        )
    tools = re.findall(r"\b(\w+)\(", full_text)
    if allowed is not None:
        tools = [t for t in tools if t in allowed]
    return f"Tools: {', '.join(dict.fromkeys(tools))}" if tools else ""


# Ordering used for a client that maps phases to sections but exports no
# SECTION_ORDER. Matches the list that was hardcoded here before clients
# declared their own, so such a client keeps its previous ordering.
_DEFAULT_SECTION_ORDER = ["planning", "monitoring", "training", "platform"]


def _sections_for_persona(persona: str) -> list[str]:
    """Derive which instruction sections a persona needs from its tool access."""
    allowed = get_allowed_tools(persona) or set(TOOL_TO_PHASE.keys())
    phases_used = {TOOL_TO_PHASE[t] for t in allowed if t in TOOL_TO_PHASE}

    # Canonical ordering is assembled from each client module's SECTION_ORDER
    # export, so adding a client never requires editing server.py.
    preferred_order: list[str] = []
    for module_path in CLIENT_MODULES.values():
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        order = getattr(module, "SECTION_ORDER", None)
        if order is None and getattr(module, "PHASE_TO_SECTION", None):
            # A client that maps phases to sections but forgets SECTION_ORDER
            # would otherwise fall through to the sorted() branch below and get
            # alphabetical ordering, silently reordering its instructions. Fall
            # back to the canonical order instead, which is what the previously
            # hardcoded list produced.
            order = _DEFAULT_SECTION_ORDER
        preferred_order.extend(order or [])

    sections_needed: set[str] = set()
    for module_path in CLIENT_MODULES.values():
        try:
            module = importlib.import_module(module_path)
            phase_to_section = getattr(module, "PHASE_TO_SECTION", {})
            for phase in phases_used:
                section = phase_to_section.get(phase)
                if section:
                    sections_needed.add(section)
        except ImportError:
            continue

    # dict.fromkeys de-duplicates while preserving order: two clients may name
    # the same section, and it must not appear twice in the result.
    ordered = list(dict.fromkeys(s for s in preferred_order if s in sections_needed))
    # Deterministic fallback: a section named in PHASE_TO_SECTION but absent
    # from every SECTION_ORDER still appears, sorted, so the result never
    # depends on set iteration order.
    extra = sorted(sections_needed - set(preferred_order))
    return ordered + extra


def _build_server_instructions(
    loaded_modules: dict[str, Any],
    persona: str,
    tier: str,
    allowed: set[str] | None = None,
    mode: str = "full",
) -> str:
    """Build server instructions from client module sections, filtered by persona and tier.

    ``allowed`` is the final set of registered tools (persona, policy and read_only
    filters applied). When omitted, the persona's tools are used. In progressive and
    semantic ``mode`` a TOOL ACCESS block follows the header, since the tools named in
    the sections are reachable only through the meta-tools.
    """
    sections = _sections_for_persona(persona)
    if allowed is None:
        allowed = get_allowed_tools(persona)

    fragments = []
    for module in loaded_modules.values():
        instruction_sections = getattr(module, "INSTRUCTION_SECTIONS", {})
        for section_name in sections:
            section = instruction_sections.get(section_name, {})
            full_text = section.get("full", "")
            derived = _derive_tier(full_text, tier, allowed) if full_text else ""
            if derived:
                fragments.append(derived)

    resource_lines = []
    for module in loaded_modules.values():
        for uri, (_, desc) in getattr(module, "CLIENT_RESOURCES", {}).items():
            resource_lines.append(f"- {uri} -> {desc}")

    result = _GLOBAL_HEADER
    tool_access = _DYNAMIC_MODE_TOOL_ACCESS.get(mode)
    if tool_access:
        result += "\n" + tool_access
    if fragments:
        result += "\n" + "\n\n".join(fragments) + "\n"
    if resource_lines and tier == "full":
        result += "\nRESOURCES (read on demand):\n" + "\n".join(resource_lines) + "\n"

    return result


def create_server(  # noqa: C901
    clients: list[str] | None = None,
    persona: str = "readonly",
    mode: str = "full",
    instruction_tier: str = "full",
    auth_provider: Any = None,
    *,
    confirmation: str = "off",
) -> FastMCP:
    """Create MCP server with dynamic client loading.

    Args:
        clients: List of client modules to load (default: ["trainer"])
                 Options: "trainer", "pipelines", "optimizer", "hub"
        persona: User role for tool filtering
        mode: Tool loading mode:
              - "full": register all tools directly (default)
              - "progressive": 3 meta-tools (list_tools, describe_tools, execute_tool)
              - "semantic": 2 meta-tools (find_tools, execute_tool)
        instruction_tier: Instruction verbosity — "full", "compact", or "minimal"
        auth_provider: Optional FastMCP auth provider for HTTP transport.
        confirmation: Human confirmation for mutating tools (``core/confirmation.py``):
              - "off": the agent's ``confirmed=True`` is enough (default)
              - "elicit": ask the user through MCP elicitation when the client can
              - "require": ask the user; refuse when the client cannot ask

    Returns:
        Configured FastMCP server instance
    """
    if clients is None:
        clients = ["trainer"]
    confirmation_mode = validate_mode(confirmation)

    from kubeflow_mcp.core.policy import set_effective_persona

    set_effective_persona(persona)

    # Single import per client — cache module refs for reuse
    loaded_modules: dict[str, Any] = {}
    clients_ready = True
    for client_name in clients:
        if client_name not in CLIENT_MODULES:
            clients_ready = False
            logger.warning(f"Unknown client '{client_name}'")
            continue
        try:
            loaded_modules[client_name] = importlib.import_module(CLIENT_MODULES[client_name])
        except ImportError as e:
            clients_ready = False
            logger.warning(f"Failed to import client '{client_name}': {e}")

    # Merge tool metadata from client modules
    all_descriptions: dict[str, str] = {}
    all_annotations: dict[str, dict] = {}
    for module in loaded_modules.values():
        all_descriptions.update(getattr(module, "CLIENT_TOOL_DESCRIPTIONS", {}))
        all_annotations.update(getattr(module, "CLIENT_TOOL_ANNOTATIONS", {}))
    all_descriptions.update(HEALTH_TOOL_DESCRIPTIONS)
    all_annotations.update(HEALTH_TOOL_ANNOTATIONS)

    # Stage 1: Get tools allowed by persona
    allowed_tools = get_allowed_tools(persona)

    # Collect tools from client modules plus server-level health tools
    # (core.health).
    tools_by_name: dict[str, Any] = {}
    for module in loaded_modules.values():
        for tool_func in getattr(module, "TOOLS", []):
            tools_by_name[tool_func.__name__] = tool_func
    for tool_func in HEALTH_TOOLS:
        tools_by_name.setdefault(tool_func.__name__, tool_func)
    all_tool_names = set(tools_by_name.keys())
    all_tool_funcs = list(tools_by_name.values())

    # Stage 2: Apply policy filters (allow/deny lists from ~/.kf-mcp-policy.yaml)
    if allowed_tools is not None:
        final_allowed = allowed_tools
    else:
        final_allowed = all_tool_names

    final_allowed = apply_policy_filters(final_allowed)

    # Stage 3: Enforce read_only policy by removing write tools.
    # Fail-closed: tools without an explicit readOnlyHint=True annotation
    # are treated as write tools and excluded. New tools MUST have
    # annotations in CLIENT_TOOL_ANNOTATIONS to be available in read_only mode.
    read_only = is_read_only()
    if read_only:
        read_tools = {
            name for name, ann in all_annotations.items() if ann.get("readOnlyHint", False)
        }
        write_tools = final_allowed - read_tools
        final_allowed = final_allowed & read_tools
        logger.info(f"read_only policy active, excluded {len(write_tools)} write tools")

    # Build instructions (persona + tier + mode aware), listing only the tools that
    # survive the persona, policy and read_only filters above
    instructions = _build_server_instructions(
        loaded_modules, persona, instruction_tier, final_allowed, mode
    )
    mcp_kwargs: dict[str, Any] = {"instructions": instructions}
    if auth_provider is not None:
        mcp_kwargs["auth"] = auth_provider
        logger.info("HTTP auth provider attached to server")
    mcp: FastMCP = FastMCP("kubeflow-mcp-server", version=__version__, **mcp_kwargs)

    # Bridge FastMCP async context into sync _audit_wrap via ContextVars
    from kubeflow_mcp.core.middleware import AuditIdentityMiddleware, ToolErrorMiddleware

    mcp.add_middleware(AuditIdentityMiddleware())
    mcp.add_middleware(ToolErrorMiddleware())

    # Filter tool funcs to only those allowed by persona + policy
    allowed_funcs = [f for f in all_tool_funcs if f.__name__ in final_allowed]

    logger.debug(f"Final allowed tools after policy: {len(final_allowed)}")

    # --- Mode dispatch ---
    valid_modes = ("full", "progressive", "semantic")
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {', '.join(valid_modes)}")

    if mode in ("progressive", "semantic"):
        init_dynamic_tools(allowed_funcs, all_descriptions, confirmation=confirmation_mode)
        meta_tools = get_mode_tools(mode)

        for meta_func in meta_tools:
            audited = _audit_wrap(
                meta_func,
                is_dynamic_execute_tool=meta_func.__name__ == "execute_tool",
            )
            mcp.tool()(audited)
            logger.debug(f"Registered meta-tool: {meta_func.__name__}")

        logger.info(
            f"Mode '{mode}': {len(meta_tools)} meta-tools proxying {len(allowed_funcs)} tools"
        )
    else:
        registered = 0
        for tool_func in allowed_funcs:
            tool_name = tool_func.__name__
            annotations = all_annotations.get(tool_name)
            description = all_descriptions.get(tool_name)
            audited = _audit_wrap(tool_func, confirmation=confirmation_mode)

            tool_kwargs: dict[str, Any] = {}
            if description:
                tool_kwargs["description"] = description
            if annotations:
                # MCP SDK v2's ToolAnnotations drops unknown fields, so tags go through
                # FastMCP's own ``tags`` and reach clients as ``_meta.fastmcp.tags``.
                annotations = dict(annotations)
                tags = annotations.pop("tags", None)
                tool_kwargs["annotations"] = annotations
                if tags:
                    tool_kwargs["tags"] = set(tags)
            mcp.tool(**tool_kwargs)(audited)
            registered += 1
            logger.debug(f"Registered tool: {tool_name}")

        logger.info(f"Full mode: registered {registered} tools")

    # Register MCP resources from client modules (all resources, always)
    resources_ready = register_resources(mcp, loaded_modules)
    register_probe_routes(mcp, is_ready=clients_ready and resources_ready)

    return mcp
