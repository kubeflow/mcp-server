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

"""Shared validation, ownership, error mapping, and REST helpers for semantic tools."""

import http.client
import json
import logging
import os
import re
import urllib.request
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import (
    ToolError,
    exception_details,
    is_k8s_forbidden,
    is_k8s_not_found,
)
from kubeflow_mcp.common.utils import (
    K8S_TIMEOUT,
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    OWNERSHIP_MANAGED,
    OWNERSHIP_MISSING,
    OWNERSHIP_UNMANAGED,
    SEMANTIC_MODEL_GROUP,
    SEMANTIC_MODEL_PLURAL,
    SEMANTIC_MODEL_VERSION,
    SEMANTIC_ROLE_ENV,
    SEMANTIC_SERVER_URL_ENV,
    SEMANTIC_TOKEN_ENV,
    SEMANTIC_USER_ENV,
    get_custom_objects_api,
    get_semantic_effective_namespace,
    get_semantic_model_ownership,
    get_semantic_server_url,
)
from kubeflow_mcp.core.policy import get_effective_persona
from kubeflow_mcp.core.security import check_namespace_allowed, validate_namespace

logger = logging.getLogger(__name__)

CRD_GROUP = SEMANTIC_MODEL_GROUP
CRD_VERSION = SEMANTIC_MODEL_VERSION
CRD_PLURAL = SEMANTIC_MODEL_PLURAL
CRD_API_VERSION = f"{CRD_GROUP}/{CRD_VERSION}"
CRD_KIND = "SemanticModel"

MAX_LIST_LIMIT = 200
MAX_MODEL_NAME_LENGTH = 128
MAX_QUERY_ROWS = 200
MAX_QUERY_CHARS = 10_000
MAX_HTTP_RESPONSE_BYTES = 1_048_576

# Semantic Operator header-mode identity headers (see semantic-operator internal/serving/auth).
SEMANTIC_USER_HEADER = "X-Semantic-User"
SEMANTIC_ROLE_HEADER = "X-Semantic-Role"

ALLOWED_FILTER_OPS = frozenset({"=", "!=", "<", "<=", ">", ">=", "IN", "NOT IN", "LIKE", "BETWEEN"})
ALLOWED_METRIC_FILTER_OPS = frozenset({"=", "!=", "<", "<=", ">", ">=", "BETWEEN"})
ALLOWED_TIME_GRAINS = frozenset({"day", "week", "month", "quarter", "year"})
ALLOWED_SORT_DIRECTIONS = frozenset({"asc", "desc"})

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_confirmed(confirmed: Any) -> ToolError | None:
    """Require the two-phase confirm flag to be a real boolean."""
    if isinstance(confirmed, bool):
        return None
    return ToolError(
        error=f"confirmed must be a boolean true or false, got {confirmed!r}",
        error_code=ErrorCode.VALIDATION_ERROR,
        hint=(
            "Call with confirmed=False (or omit it) for the preview, then repeat "
            "the call with confirmed=True to execute"
        ),
    )


def validate_limit(limit: Any, *, maximum: int = MAX_LIST_LIMIT) -> ToolError | None:
    """Validate a positive integer limit."""
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= maximum:
        return ToolError(
            error=f"limit must be between 1 and {maximum}, got {limit!r}",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    return None


def validate_model_name(model: Any, field: str = "model") -> ToolError | None:
    """Validate a published semantic model name used in Semantic Server REST paths."""
    if not isinstance(model, str) or not model.strip():
        return ToolError(error=f"{field} is required", error_code=ErrorCode.VALIDATION_ERROR)
    if (
        len(model) > MAX_MODEL_NAME_LENGTH
        or _CONTROL_CHARS.search(model)
        or ".." in model
        or not _MODEL_NAME_RE.fullmatch(model)
    ):
        return ToolError(
            error=(
                f"Invalid {field} {model!r}: expected alphanumeric characters with "
                "optional '.', '-', or '_' (no slashes or path segments)"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
            hint="Find published semantic models with list_semantic_models()",
        )
    return None


def resolve_namespace(namespace: str | None) -> tuple[str | None, ToolError | None]:
    """Resolve and policy-check the namespace for SemanticModel CRD operations."""
    if namespace is not None:
        format_err = validate_namespace(namespace)
        if format_err is not None:
            return None, format_err
    try:
        effective = get_semantic_effective_namespace(namespace)
    except Exception as e:
        logger.warning("Cannot resolve semantic namespace: %s", e)
        return None, ToolError(
            error=(
                "Cannot resolve the namespace for Semantic Operator; pass namespace= explicitly"
            ),
            error_code=ErrorCode.PERMISSION_DENIED,
        )
    ns_err = check_namespace_allowed(effective)
    if ns_err is not None:
        return None, ns_err
    return effective, None


def authorize_semantic_snapshot(
    cr: dict[str, Any], name: str, namespace: str, *, action: str
) -> ToolError | None:
    """Enforce MCP ownership rules against an already-fetched ``SemanticModel`` snapshot."""
    labels = (cr.get("metadata") or {}).get("labels") or {}
    if labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE:
        return None
    if get_effective_persona() == "platform-admin":
        return None
    return ToolError(
        error=(
            f"SemanticModel '{name}' in namespace '{namespace}' was not created by "
            f"kubeflow-mcp and cannot be {action} by persona '{get_effective_persona()}'"
        ),
        error_code=ErrorCode.VALIDATION_ERROR,
        hint="Only platform-admin can modify or delete unmanaged SemanticModel resources",
    )


def get_authorized_semantic_model(
    name: str, namespace: str, *, action: str, api: Any | None = None
) -> tuple[dict[str, Any] | None, ToolError | None]:
    """Fetch a ``SemanticModel`` CR once and authorize ownership on that exact snapshot.

    Returning the checked snapshot ensures subsequent update/delete operations bind
    to the same ``uid`` and ``resourceVersion`` that passed authorization (no TOCTOU).
    """
    try:
        client = api if api is not None else get_custom_objects_api()
        raw = client.get_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=namespace,
            plural=CRD_PLURAL,
            name=name,
            _request_timeout=K8S_TIMEOUT,
        )
    except Exception as e:
        if is_k8s_not_found(e):
            return None, ToolError(
                error=f"SemanticModel '{name}' not found in namespace '{namespace}'",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
                hint="List available models with list_semantic_models()",
            )
        if is_k8s_forbidden(e):
            return None, ToolError(
                error=f"Permission denied while checking SemanticModel '{name}' in '{namespace}'",
                error_code=ErrorCode.PERMISSION_DENIED,
                details=exception_details(e),
            )
        return None, semantic_k8s_error(e, f"get SemanticModel '{name}' in namespace '{namespace}'")

    cr = raw if isinstance(raw, dict) else {}
    auth_err = authorize_semantic_snapshot(cr, name, namespace, action=action)
    if auth_err is not None:
        return None, auth_err
    return cr, None


def check_ownership(name: str, namespace: str, *, action: str) -> ToolError | None:
    """Enforce existence and MCP ownership rules before mutating a SemanticModel CR."""
    try:
        ownership = get_semantic_model_ownership(name, namespace)
    except Exception as e:
        if is_k8s_forbidden(e):
            return ToolError(
                error=f"Permission denied while checking SemanticModel '{name}' in '{namespace}'",
                error_code=ErrorCode.PERMISSION_DENIED,
                details=exception_details(e),
            )
        return semantic_k8s_error(e, f"check ownership of SemanticModel '{name}'")

    if ownership == OWNERSHIP_MISSING:
        return ToolError(
            error=f"SemanticModel '{name}' not found in namespace '{namespace}'",
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
            hint="List available models with list_semantic_models()",
        )
    if ownership == OWNERSHIP_MANAGED:
        return None
    if ownership == OWNERSHIP_UNMANAGED:
        if get_effective_persona() == "platform-admin":
            return None
        return ToolError(
            error=(
                f"SemanticModel '{name}' in namespace '{namespace}' was not created by "
                f"kubeflow-mcp and cannot be {action} by persona '{get_effective_persona()}'"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
            hint="Only platform-admin can modify or delete unmanaged SemanticModel resources",
        )
    return ToolError(
        error=f"Could not verify ownership of SemanticModel '{name}' in namespace '{namespace}'",
        error_code=ErrorCode.KUBERNETES_ERROR,
    )


def semantic_k8s_error(exc: Exception, action: str) -> ToolError:
    """Map a Kubernetes API exception to a structured ``ToolError``."""
    if isinstance(exc, TimeoutError):
        return ToolError(error=str(exc), error_code=ErrorCode.TIMEOUT)
    if is_k8s_not_found(exc):
        return ToolError(
            error=f"Not found while trying to {action}",
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
            hint=(
                "Verify the SemanticModel name and ensure the semanticmodels.semantic.ossie.io "
                "CRD is installed on the cluster"
            ),
        )
    if is_k8s_forbidden(exc):
        return ToolError(
            error=f"Permission denied while trying to {action}",
            error_code=ErrorCode.PERMISSION_DENIED,
            details=exception_details(exc),
        )
    if getattr(exc, "status", None) == 409:
        return ToolError(
            error=f"Conflict while trying to {action}: resource already exists or was modified",
            error_code=ErrorCode.VALIDATION_ERROR,
            details=exception_details(exc),
            hint="Re-read the resource with get_semantic_model() and retry",
        )
    logger.warning("Failed to %s: %s", action, exc, exc_info=True)
    return ToolError(
        error=f"Failed to {action}: {exc}",
        error_code=ErrorCode.KUBERNETES_ERROR,
        details=exception_details(exc),
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so bearer tokens and identity headers never leave the server host."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise HTTPError(req.full_url, code, f"Redirect refused: {msg}", headers, fp)


def _extract_error_message(raw_body: bytes, fallback: str) -> str:
    if not raw_body:
        return fallback
    try:
        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict) and parsed.get("error"):
            return str(parsed["error"])
    except (ValueError, TypeError):
        pass
    text = raw_body.decode("utf-8", errors="replace").strip()
    return text[:300] if text else fallback


_HTTP_ERROR_CODES: dict[int, str] = {
    400: ErrorCode.VALIDATION_ERROR,
    401: ErrorCode.PERMISSION_DENIED,
    403: ErrorCode.PERMISSION_DENIED,
    404: ErrorCode.RESOURCE_NOT_FOUND,
    429: ErrorCode.RATE_LIMITED,
}


def _build_semantic_headers(
    base_url: str, has_body: bool
) -> tuple[dict[str, str] | None, ToolError | None]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if has_body:
        headers["Content-Type"] = "application/json"
    token = os.environ.get(SEMANTIC_TOKEN_ENV, "").strip()
    user = os.environ.get(SEMANTIC_USER_ENV, "").strip()
    role = os.environ.get(SEMANTIC_ROLE_ENV, "").strip()
    auth_envs = [
        env_name
        for env_name, val in (
            (SEMANTIC_TOKEN_ENV, token),
            (SEMANTIC_USER_ENV, user),
            (SEMANTIC_ROLE_ENV, role),
        )
        if val
    ]
    if auth_envs and urlparse(base_url).scheme != "https":
        joined = ", ".join(auth_envs)
        return None, ToolError(
            error=(
                f"Refusing to send {joined} over plain HTTP "
                f"({SEMANTIC_SERVER_URL_ENV} must use https:// when authentication or "
                "identity headers are configured)"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
            hint=(
                f"Configure an https:// {SEMANTIC_SERVER_URL_ENV} or unset {joined} for "
                "unauthenticated in-cluster HTTP"
            ),
        )
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if user:
        headers[SEMANTIC_USER_HEADER] = user
    if role:
        headers[SEMANTIC_ROLE_HEADER] = role
    return headers, None


def _map_http_error(exc: HTTPError) -> ToolError:
    try:
        err_body = exc.read(4096) if hasattr(exc, "read") else b""
    except (OSError, http.client.HTTPException):
        err_body = b""
    message = _extract_error_message(err_body, f"HTTP {exc.code} {exc.reason}")
    code = _HTTP_ERROR_CODES.get(exc.code, ErrorCode.SDK_ERROR)
    return ToolError(error=f"Semantic Server error ({exc.code}): {message}", error_code=code)


def semantic_server_request(
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, ToolError | None]:
    """Call the Semantic Server REST API with strict URL, auth, redirect, and byte bounds."""
    base_url = get_semantic_server_url()
    if not base_url:
        return None, ToolError(
            error=f"{SEMANTIC_SERVER_URL_ENV} is not configured on the MCP server",
            error_code=ErrorCode.VALIDATION_ERROR,
            hint=(
                f"Set {SEMANTIC_SERVER_URL_ENV} (e.g. https://semantic-server.kubeflow:8443) "
                "on the server host to enable Semantic Operator query tools"
            ),
        )

    headers, header_err = _build_semantic_headers(base_url, body is not None)
    if header_err is not None or headers is None:
        return None, header_err

    payload_bytes = (
        json.dumps(body, separators=(",", ":")).encode("utf-8") if body is not None else None
    )
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=payload_bytes,
        headers=headers,
        method=method,
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=K8S_TIMEOUT) as resp:
            raw = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
            if len(raw) > MAX_HTTP_RESPONSE_BYTES:
                return None, ToolError(
                    error=(
                        f"Semantic Server response exceeded {MAX_HTTP_RESPONSE_BYTES} bytes; "
                        "narrow the request or lower limit"
                    ),
                    error_code=ErrorCode.VALIDATION_ERROR,
                )
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                return None, ToolError(
                    error="Semantic Server returned an unexpected non-object JSON payload",
                    error_code=ErrorCode.SDK_ERROR,
                )
            return parsed, None
    except HTTPError as e:
        return None, _map_http_error(e)
    except TimeoutError as e:
        return None, ToolError(
            error=f"Semantic Server request timed out: {e}", error_code=ErrorCode.TIMEOUT
        )
    except (URLError, OSError, UnicodeError, http.client.HTTPException) as e:
        logger.warning("Semantic Server request %s %s failed: %s", method, path, e)
        return None, ToolError(
            error=f"Could not reach Semantic Server: {e}",
            error_code=ErrorCode.SDK_ERROR,
            details=exception_details(e),
        )
    except (ValueError, TypeError) as e:
        return None, ToolError(
            error=f"Semantic Server returned invalid JSON: {e}",
            error_code=ErrorCode.SDK_ERROR,
        )
