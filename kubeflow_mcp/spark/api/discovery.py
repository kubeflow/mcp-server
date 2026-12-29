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

"""Discovery tools for SparkConnect sessions."""

import logging
from datetime import datetime, timezone
from typing import Any

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import (
    ToolError,
    ToolResponse,
    exception_details,
    is_k8s_forbidden,
    is_k8s_not_found,
)
from kubeflow_mcp.common.utils import get_spark_client_for_namespace
from kubeflow_mcp.core.security import check_namespace_allowed, validate_k8s_name
from kubeflow_mcp.spark.types import session_info_to_dict

logger = logging.getLogger(__name__)

MAX_LIST_LIMIT = 500

# SparkConnectState values in kubeflow[spark] 0.5.0. A filter outside them can
# never match, so it is refused instead of silently returning nothing. Pinned by
# ``sdk_contracts_test.py``.
SESSION_STATES = ("Provisioning", "Ready", "Running", "NotReady", "Failed")

# The Spark Operator only ever sets Ready or NotReady on a SparkConnect (checked
# through v2.6.1), never Failed. A server that cannot start (image pull failure,
# crash loop, unschedulable pod) therefore stays NotReady until the cause clears,
# which may be never, and "poll until Ready" might not end. Past this age the hints
# switch to diagnosis. It matches create_spark_session's default readiness timeout.
STALLED_SESSION_SECONDS = 300


def _session_age_seconds(created: Any) -> float | None:
    """Seconds since *created*, or None when the timestamp is missing."""
    if not isinstance(created, datetime):
        return None
    if created.tzinfo is None:
        # Kubernetes timestamps are UTC; treat a naive value the same way.
        created = created.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - created).total_seconds()


def _format_age(age: float) -> str:
    """Whole minutes, or whole hours once a stalled session is past two hours."""
    minutes = int(age // 60)
    return f"{minutes // 60} hours" if minutes >= 120 else f"{minutes} minutes"


def _call_hint(tool: str, name: str, namespace: str | None) -> str:
    """Render a tool call for ``next_steps``.

    The namespace is spelled out because the tools fall back to the default
    namespace: a name-only hint for a session in another namespace would read
    the logs of, or delete, a same-named session elsewhere.
    """
    if namespace:
        return f"{tool}(name='{name}', namespace='{namespace}')"
    return f"{tool}(name='{name}')"


def _starting_session_steps(
    name: str, namespace: str | None, driver_pod: str | None, age: float | None
) -> list[str]:
    """Next steps for a session that is not Ready yet: poll, or diagnose once it stalls."""
    if age is None or age < STALLED_SESSION_SECONDS:
        return [
            f"{_call_hint('get_spark_session', name, namespace)} — poll until state is Ready. "
            f"If it is still not Ready after {STALLED_SESSION_SECONDS // 60} minutes, stop "
            "polling and look for the cause: the operator never marks a stuck session Failed",
        ]
    stalled_for = _format_age(age)
    if driver_pod:
        # Pod events come first: when the image cannot be pulled or the pod is not
        # scheduled, the container never starts and there are no logs to read.
        steps = [
            f"Not Ready after {stalled_for} — check the server pod's events for image "
            f"pull or scheduling errors: kubectl describe pod {driver_pod}"
            + (f" -n {namespace}" if namespace else ""),
            f"{_call_hint('get_spark_session_logs', name, namespace)} — if the container "
            "has started, look for startup errors or a crash loop in the driver output",
        ]
    else:
        # No server pod means nothing to read logs from; the operator is the suspect.
        steps = [
            f"Not Ready after {stalled_for} and no server pod exists yet — check that "
            "the Spark Operator is running and that the namespace has quota for the "
            "server pod",
        ]
    steps.append(
        f"{_call_hint('delete_spark_session', name, namespace)} — preview the teardown, "
        "then repeat with confirmed=True and recreate with corrected settings"
    )
    return steps


def list_spark_sessions(
    state: str | None = None,
    namespace: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List SparkConnect sessions.

    Args:
        state: Filter by session state: ``Provisioning``, ``Ready``, ``Running``,
            ``NotReady``, ``Failed``. Case-insensitive. Any other value is
            rejected with ``VALIDATION_ERROR``.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.
        limit: Maximum sessions to return. Defaults to 50.

    Returns:
        dict: Response containing:

        - ``sessions`` (list): Sessions with ``name``, ``state``, ``namespace``,
          ``service_name``, ``driver_pod_name``
        - ``total`` (int): Total matching sessions
        - ``truncated`` (bool): True when ``limit`` cut the list, so more exist

    Example:
        >>> list_spark_sessions(state="Ready")
        {"data": {"sessions": [{"name": "spark-connect-ab12", "state": "Ready"}],
                  "total": 1, "truncated": False}}
    """
    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    want = None
    if state is not None:
        want = state.strip().lower()
        if want not in {s.lower() for s in SESSION_STATES}:
            return ToolError(
                error=f"Unsupported state '{state}'",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={"supported_states": sorted(SESSION_STATES)},
            ).model_dump()

    if limit < 1:
        return ToolError(
            error=f"limit must be >= 1, got {limit}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()
    limit = min(limit, MAX_LIST_LIMIT)

    try:
        client = get_spark_client_for_namespace(namespace)
        sessions = [session_info_to_dict(s) for s in client.list_sessions()]

        if want is not None:
            sessions = [s for s in sessions if (s.get("state") or "").lower() == want]

        shown = sessions[:limit]
        return ToolResponse(
            data={
                "sessions": shown,
                "total": len(sessions),
                # Signal the cut so an agent knows to raise `limit` rather than
                # assuming it has seen every session.
                "truncated": len(shown) < len(sessions),
            }
        ).model_dump()

    except ImportError as e:
        return ToolError(error=str(e), error_code=ErrorCode.SDK_ERROR).model_dump()
    except Exception as e:
        logger.warning("list_spark_sessions() failed: %s", e, exc_info=True)
        if is_k8s_forbidden(e):
            return ToolError(
                error="Permission denied listing SparkConnect sessions"
                + (f" in namespace '{namespace}'" if namespace else ""),
                error_code=ErrorCode.PERMISSION_DENIED,
                details=exception_details(e),
                hint="Check RBAC: listing sessions needs 'list' on sparkconnects in the namespace.",
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()


def get_spark_session(name: str, namespace: str | None = None) -> dict[str, Any]:
    """Get details of a specific SparkConnect session.

    Args:
        name: The SparkConnect session name.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.

    Returns:
        dict: Response containing ``name``, ``namespace``, ``state``,
        ``service_name``, ``driver_pod_name``, ``pod_ip``, ``creation_timestamp``,
        and (for failed/not-ready sessions) ``next_steps``.

    Raises:
        ToolError: If the session is not found (``RESOURCE_NOT_FOUND``).
    """
    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    name_err = validate_k8s_name(name, "session name")
    if name_err is not None:
        return name_err.model_dump()

    try:
        client = get_spark_client_for_namespace(namespace)
        info = client.get_session(name)
        data = session_info_to_dict(info)

        state = (data.get("state") or "").lower()
        # The session's own namespace, so the hints target this session.
        session_ns = data.get("namespace") or namespace
        next_steps: list[str] = []
        if state == "failed":
            next_steps = [
                f"{_call_hint('get_spark_session_logs', name, session_ns)} — check driver "
                "output for the failure",
                f"{_call_hint('delete_spark_session', name, session_ns)} — preview the "
                "teardown, then repeat with confirmed=True",
            ]
        elif state in ("notready", "provisioning"):
            age = _session_age_seconds(getattr(info, "creation_timestamp", None))
            next_steps = _starting_session_steps(name, session_ns, data.get("driver_pod_name"), age)
        if next_steps:
            data["next_steps"] = next_steps

        return ToolResponse(data=data).model_dump()

    except ImportError as e:
        return ToolError(error=str(e), error_code=ErrorCode.SDK_ERROR).model_dump()
    except Exception as e:
        logger.warning("get_spark_session(%s) failed: %s", name, e, exc_info=True)
        if is_k8s_not_found(e):
            return ToolError(
                error=f"SparkConnect session '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        if is_k8s_forbidden(e):
            return ToolError(
                error=f"Permission denied reading SparkConnect session '{name}'",
                error_code=ErrorCode.PERMISSION_DENIED,
                details=exception_details(e),
                hint="Check RBAC: reading a session needs 'get' on sparkconnects in the namespace.",
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()
