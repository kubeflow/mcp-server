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

"""Dynamic toolsets for token-efficient tool discovery.

Implements two approaches from https://www.speakeasy.com/blog/100x-token-reduction-dynamic-toolsets:

1. **Progressive** — 3 meta-tools with hierarchical phase-based lookup.
   Agent calls list_tools() → describe_tools() → execute_tool().
   Initial token cost: ~85 tokens (vs ~200 for full mode).

2. **Semantic** — 2 meta-tools with embedding or keyword similarity search.
   Agent calls find_tools("natural language") → execute_tool().
   Initial token cost: ~69 tokens (vs ~200 for full mode).

Both modes register onto the MCP server like normal tools, so any MCP
client (Claude, Cursor, VS Code, MCP Inspector) benefits from reduced
tool schema overhead.
"""

import inspect
import logging
import threading
import warnings
from collections.abc import Callable
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from kubeflow_mcp.common.constants import (
    TOOL_PHASES,
    TOOL_TO_PHASE,
    ErrorCode,
    record_tool_result,
)
from kubeflow_mcp.common.types import ToolError, exception_details
from kubeflow_mcp.core.resilience import get_breaker

logger = logging.getLogger(__name__)

# Populated by init_dynamic_tools() after server knows which tools are loaded.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {}
TOOL_HIERARCHY: dict[str, list[str]] = {}

# The mode the server registered meta-tools for, recorded by init_dynamic_tools()
# alongside the registry it describes. Recovery hints must name a tool the agent can
# actually call, and the two modes expose different meta-tools: describe_tools and
# list_tools exist only in progressive, find_tools only in semantic. This is the
# only mode state; the hint builders below take the mode as an argument, so moving
# the registry onto each server (#348) moves this value with it.
_active_mode: str = "progressive"


def _unknown_tool_hint(mode: str) -> str:
    """Point the agent at the discovery call that works in ``mode``.

    find_tools requires a query, so the semantic hint passes the list-all query
    that find_tools already recognises rather than a bare call that would fail.
    """
    discovery = 'find_tools(query="all")' if mode == "semantic" else "list_tools()"
    return f"Call {discovery} to see the tools this server exposes."


def _bad_arguments_hint(tool_name: str, mode: str) -> str:
    """Suggest a recovery step that is callable in ``mode``.

    Semantic mode registers no tool that returns a parameter schema, so the hint
    points at the field named in the message rather than at describe_tools, which
    is not registered there.
    """
    if mode == "semantic":
        return "The message names the invalid field. Correct it and retry."
    return (
        f"Call describe_tools(['{tool_name}']) for the parameter schema, "
        "then retry with corrected arguments."
    )


def _build_args_model(func: Callable) -> type[BaseModel]:
    """Build a pydantic model of a tool's parameters for execute_tool to validate against.

    Full mode validates through FastMCP, which coerces input such as ``"false"`` to
    ``False``. Without the same coercion here, ``confirmed="false"`` reaches the tool
    as a truthy string and skips the confirm gate. The model only validates, so
    execute_tool can reject bad arguments before it touches the circuit breaker.
    """
    # include_extras keeps Annotated metadata such as Field(ge=1); without it the
    # constraint is dropped and execute_tool accepts values full mode rejects.
    hints = get_type_hints(func, include_extras=True)
    fields: dict[str, Any] = {}
    for name, param in inspect.signature(func).parameters.items():
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[name] = (hints.get(name, Any), default)
    return create_model(
        f"{func.__name__}_arguments",
        __config__=ConfigDict(extra="forbid", protected_namespaces=()),
        **fields,
    )


def _format_validation_error(error: ValidationError) -> str:
    """Summarize validation errors as ``field: message``.

    Built from the error list rather than ``str(error)``, which echoes the rejected
    input and could put a token passed in the wrong field into the response.
    """
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc']) or 'arguments'}: {err['msg']}"
        for err in error.errors()
    )


def init_dynamic_tools(
    tool_funcs: list[Callable],
    descriptions: dict[str, str],
    mode: str = "progressive",
) -> None:
    """Initialize the dynamic tool registry from loaded tool functions.

    Must be called before any meta-tool is invoked. Typically called by
    create_server() after collecting tools from client modules.

    ``mode`` is recorded so recovery hints name a meta-tool that is registered
    in that mode. It does not select the meta-tools themselves; create_server
    does that through get_mode_tools().
    """
    global _active_mode
    _active_mode = mode
    _embedding_cache.reset()
    TOOL_REGISTRY.clear()
    TOOL_HIERARCHY.clear()

    for phase in TOOL_PHASES:
        TOOL_HIERARCHY[phase] = []

    for func in tool_funcs:
        name = func.__name__
        doc = func.__doc__ or ""
        category = TOOL_TO_PHASE.get(name, "other")
        short_desc = descriptions.get(name, doc.split("\n")[0] if doc else name)

        TOOL_REGISTRY[name] = {
            "name": name,
            "category": category,
            "description": short_desc,
            "full_doc": doc,
            "func": func,
            "args_model": _build_args_model(func),
        }
        TOOL_HIERARCHY.setdefault(category, []).append(name)

    logger.info(
        f"Dynamic tool registry initialized: {len(TOOL_REGISTRY)} tools, "
        f"{len(TOOL_HIERARCHY)} categories"
    )


# =============================================================================
# Progressive mode: list_tools → describe_tools → execute_tool
# =============================================================================


def list_tools(prefix: str = "") -> dict[str, Any]:
    """List available tools by category or prefix.

    Start with no prefix to see categories, then drill down.

    Args:
        prefix: Filter. Examples:
            - "" → list all categories with tool counts
            - "planning" → list planning tools
            - "training" → list training tools

    Returns:
        Categories and matching tools.
    """
    if not prefix:
        return {
            "categories": list(TOOL_HIERARCHY.keys()),
            "category_tools": {cat: len(tools) for cat, tools in TOOL_HIERARCHY.items()},
            "hint": "Use list_tools('category_name') to see tools in a category",
        }

    if prefix in TOOL_HIERARCHY:
        tools = TOOL_HIERARCHY[prefix]
        return {
            "category": prefix,
            "tools": [{"name": t, "description": TOOL_REGISTRY[t]["description"]} for t in tools],
            "hint": "Use describe_tools(['tool_name']) to get full schema",
        }

    matching = [
        {"name": name, "description": info["description"]}
        for name, info in TOOL_REGISTRY.items()
        if name.startswith(prefix) or prefix in name
    ]
    return {
        "prefix": prefix,
        "matching_tools": matching,
        "hint": "Use describe_tools(['tool_name']) to get full schema",
    }


def _tool_parameters(name: str) -> dict[str, Any]:
    """Parameter names, types and defaults of a registered tool."""
    sig = inspect.signature(TOOL_REGISTRY[name]["func"])
    params: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        param_info: dict[str, Any] = {"type": "any"}
        if param.annotation != inspect.Parameter.empty:
            param_info["type"] = str(param.annotation)
        if param.default != inspect.Parameter.empty:
            param_info["default"] = param.default
        params[param_name] = param_info
    return params


def describe_tools(tool_names: list[str]) -> dict[str, Any]:
    """Get detailed schema for specific tools.

    Call after list_tools() to get parameter information before executing.

    Args:
        tool_names: List of tool names to describe (max 5 at a time).

    Returns:
        Tool schemas with parameter types and defaults.
    """
    if len(tool_names) > 5:
        return ToolError(
            error="Max 5 tools at a time to conserve tokens",
            error_code=ErrorCode.VALIDATION_ERROR,
            tool="describe_tools",
        ).model_dump()

    results: list[dict[str, Any]] = []
    for name in tool_names:
        if name not in TOOL_REGISTRY:
            results.append(
                {"name": name, "error": "Tool not found", "error_code": ErrorCode.TOOL_NOT_FOUND}
            )
            continue

        tool = TOOL_REGISTRY[name]
        results.append(
            {
                "name": name,
                "category": tool["category"],
                "description": tool["full_doc"],
                "parameters": _tool_parameters(name),
            }
        )

    return {"tools": results}


def execute_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a discovered tool by name.

    Look up the tool's parameters first: describe_tools() in progressive mode,
    or the find_tools() results in semantic mode.

    Args:
        tool_name: Name of the tool to execute.
        arguments: Tool arguments as key-value pairs.

    Returns:
        Tool execution result.
    """
    if tool_name not in TOOL_REGISTRY:
        return ToolError(
            error=f"Tool '{tool_name}' not found",
            error_code=ErrorCode.TOOL_NOT_FOUND,
            details={"available": list(TOOL_REGISTRY.keys())},
            hint=_unknown_tool_hint(_active_mode),
            tool=tool_name,
        ).model_dump()

    func = TOOL_REGISTRY[tool_name]["func"]

    # Validate and coerce before touching the breaker: bad arguments are a caller
    # mistake, and returning after acquire() would also leak a half-open probe slot.
    try:
        validated = TOOL_REGISTRY[tool_name]["args_model"].model_validate(arguments or {})
    except ValidationError as e:
        return ToolError(
            error=f"Invalid arguments for '{tool_name}': {_format_validation_error(e)}",
            error_code=ErrorCode.VALIDATION_ERROR,
            hint=_bad_arguments_hint(tool_name, _active_mode),
            tool=tool_name,
        ).model_dump()
    # Pass every field, defaults included, as full mode does: a parameter whose default is
    # a pydantic Field() would otherwise receive the FieldInfo object instead of its value.
    args = {name: getattr(validated, name) for name in type(validated).model_fields}

    breaker = get_breaker(tool_name)
    generation = breaker.acquire()
    if generation is None:
        return ToolError(
            error=f"Circuit breaker open for '{tool_name}' — K8s API may be degraded. Retries automatically after recovery timeout.",
            error_code=ErrorCode.CIRCUIT_OPEN,
            tool=tool_name,
        ).model_dump()

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=Warning, module="urllib3")
            result = func(**args)
    except Exception as e:
        breaker.record_failure(generation)
        logger.warning("execute_tool failed: %s", tool_name, exc_info=True)
        return ToolError(
            error=str(e),
            error_code=ErrorCode.SDK_ERROR,
            details=exception_details(e),
            tool=tool_name,
        ).model_dump()

    record_tool_result(breaker, result, generation)
    if isinstance(result, dict):
        return result
    return {"result": result}


PROGRESSIVE_TOOLS: list[Callable] = [list_tools, describe_tools, execute_tool]


# =============================================================================
# Semantic mode: find_tools → execute_tool
# =============================================================================


class _EmbeddingCache:
    """Lazy-loaded embedding cache for semantic search."""

    def __init__(self):
        self._embeddings: dict[str, list[float]] | None = None
        self._model = None
        self._unavailable = False
        self._lock = threading.Lock()

    def get(self) -> tuple[dict[str, list[float]] | None, Any]:
        cached = self._cached()
        if cached is not None:
            return cached

        # One loader at a time. Without this, concurrent find_tools() calls all read
        # _unavailable as False and each start their own model download.
        with self._lock:
            cached = self._cached()
            if cached is not None:
                return cached
            return self._load()

    def _cached(self) -> tuple[dict[str, list[float]] | None, Any] | None:
        """Return the hit or the recorded failure, or None when a load is needed."""
        if self._embeddings is not None:
            return self._embeddings, self._model
        if self._unavailable:
            return None, None
        return None

    def _load(self) -> tuple[dict[str, list[float]] | None, Any]:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.debug("sentence-transformers not installed, falling back to keyword search")
            return self._mark_unavailable()
        except Exception as e:
            # A broken native dependency raises OSError or RuntimeError from the import
            # itself, which would otherwise escape find_tools().
            logger.warning("Semantic search is unavailable, falling back to keyword search: %s", e)
            return self._mark_unavailable()

        try:
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            descriptions = [
                f"{info['description']}. Category: {info['category']}. {info['full_doc'][:200]}"
                for info in TOOL_REGISTRY.values()
            ]
            embeddings = self._model.encode(descriptions)
            self._embeddings = {
                name: emb.tolist()
                for name, emb in zip(TOOL_REGISTRY.keys(), embeddings, strict=True)
            }
            return self._embeddings, self._model
        except Exception as e:
            # Covers the model download and the encode pass: either way there are no
            # embeddings to search.
            logger.warning("Semantic search is unavailable, falling back to keyword search: %s", e)
            return self._mark_unavailable()

    def _mark_unavailable(self) -> tuple[None, None]:
        """Remember the failure so every call doesn't repeat work that just failed.

        Cleared by reset(), which init_dynamic_tools() calls, so a rebuilt registry
        tries the model again once the underlying problem is fixed.
        """
        self._unavailable = True
        self._model = None
        return None, None

    def reset(self) -> None:
        with self._lock:
            self._embeddings = None
            self._model = None
            self._unavailable = False


_embedding_cache = _EmbeddingCache()


MAX_QUERY_LENGTH = 500
MAX_TOP_K = 20


def find_tools(query: str, top_k: int = 5) -> dict[str, Any]:
    """Find relevant tools using semantic or keyword search.

    Describe what you want to accomplish in natural language.

    Args:
        query: Natural language description. Examples:
            - "all" → list every available tool
            - "check GPU availability in the cluster"
            - "fine-tune a language model"
            - "view logs from a training job"
            - "delete a failed job"
        top_k: Number of results (default 5, ignored when query="all").

    Returns:
        Matching tools ranked by relevance.
    """
    if len(query) > MAX_QUERY_LENGTH:
        return ToolError(
            error=f"Query too long ({len(query)} chars, max {MAX_QUERY_LENGTH})",
            error_code=ErrorCode.VALIDATION_ERROR,
            tool="find_tools",
        ).model_dump()
    top_k = max(1, min(top_k, MAX_TOP_K))
    query_lower = query.strip().lower()
    _list_all = {
        "*",
        "all",
        "list",
        "list all",
        "all tools",
        "available tools",
        "what tools",
        "show tools",
        "show all",
        "every tool",
        "everything",
        "available",
        "what's available",
        "whats available",
    }
    if query_lower in _list_all or "all tool" in query_lower or "available tool" in query_lower:
        return {
            "query": query,
            "total": len(TOOL_REGISTRY),
            "tools": [
                {"name": name, "description": info["description"], "category": info["category"]}
                for name, info in TOOL_REGISTRY.items()
            ],
            "hint": (
                "Search for a tool by name or task to see its parameters, "
                "then use execute_tool(tool_name, {args}) to run it"
            ),
        }

    embeddings, model = _embedding_cache.get()

    if embeddings is None:
        return _keyword_search(query, top_k)

    try:
        import numpy as np

        query_embedding = model.encode([query])[0]
        scores = {}
        for name, tool_emb in embeddings.items():
            q_norm = np.linalg.norm(query_embedding)
            t_norm = np.linalg.norm(tool_emb)
            if q_norm == 0 or t_norm == 0:
                scores[name] = 0.0
            else:
                scores[name] = float(np.dot(query_embedding, tool_emb) / (q_norm * t_norm))
        sorted_tools = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    except Exception:
        logger.debug("Embedding search failed, falling back to keyword search")
        return _keyword_search(query, top_k)

    return {
        "query": query,
        "tools": [
            {
                "name": name,
                "description": TOOL_REGISTRY[name]["description"],
                "category": TOOL_REGISTRY[name]["category"],
                "relevance": f"{score:.2f}",
                "parameters": _tool_parameters(name),
            }
            for name, score in sorted_tools
        ],
        "hint": "Use execute_tool(tool_name, {args}) to run a tool",
    }


def _keyword_search(query: str, top_k: int = 5) -> dict[str, Any]:
    """Fallback keyword search when embeddings unavailable."""
    query_lower = query.lower()
    keywords = query_lower.split()

    scores = {}
    for name, info in TOOL_REGISTRY.items():
        text = f"{name} {info['description']} {info['category']}".lower()
        score = sum(1 for kw in keywords if kw in text)
        if score > 0:
            scores[name] = score

    sorted_tools = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return {
        "query": query,
        "mode": "keyword_fallback",
        "tools": [
            {
                "name": name,
                "description": TOOL_REGISTRY[name]["description"],
                "category": TOOL_REGISTRY[name]["category"],
                "parameters": _tool_parameters(name),
            }
            for name, _ in sorted_tools
        ],
        "hint": "Use execute_tool(tool_name, {args}) to run a tool",
    }


SEMANTIC_TOOLS: list[Callable] = [find_tools, execute_tool]


# =============================================================================
# Factory
# =============================================================================

TOOL_MODES = {
    "full": "All tools registered directly on MCP server",
    "progressive": "3 meta-tools: list_tools → describe_tools → execute_tool",
    "semantic": "2 meta-tools: find_tools → execute_tool",
}


def get_mode_tools(mode: str) -> list[Callable]:
    """Get meta-tool functions for the given mode."""
    if mode == "semantic":
        return SEMANTIC_TOOLS
    if mode == "progressive":
        return PROGRESSIVE_TOOLS
    raise ValueError(f"Unknown dynamic mode: {mode}. Use 'progressive' or 'semantic'.")
