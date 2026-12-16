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

"""Monitoring and drift diagnostics for Kubeflow Semantic Operator resources."""

from typing import Any

from kubeflow_mcp.common.types import ToolResponse
from kubeflow_mcp.common.utils import K8S_TIMEOUT, get_core_v1_api, get_custom_objects_api
from kubeflow_mcp.core.security import validate_k8s_name
from kubeflow_mcp.semantic.api._common import (
    CRD_GROUP,
    CRD_KIND,
    CRD_PLURAL,
    CRD_VERSION,
    resolve_namespace,
    semantic_k8s_error,
    validate_limit,
)
from kubeflow_mcp.semantic.types import (
    MAX_EVENTS,
    MAX_MODELS,
    drift_report_for_model,
    event_to_dict,
)


def check_semantic_drift(
    name: str | None = None,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Check one or all ``SemanticModel`` resources for schema drift and health issues.

    Inspects ``status.conditions`` (``Validated``, ``Compiled``, ``Published``,
    ``DriftDetected``, ``ViewsReady``) and ``status.bindings`` to pinpoint physical
    warehouse schema drift or failing reconciliation steps.

    Args:
        name: Specific ``SemanticModel`` name. Checks all models in the namespace when omitted.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing per-model drift reports, summary counts, and ``next_steps``.
    """
    if name is not None:
        name_err = validate_k8s_name(name, "name")
        if name_err is not None:
            return name_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        api = get_custom_objects_api()
        if name is not None:
            cr = api.get_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=ns,
                plural=CRD_PLURAL,
                name=name,
                _request_timeout=K8S_TIMEOUT,
            )
            crs = [cr] if isinstance(cr, dict) else []
            truncated = False
        else:
            raw = api.list_namespaced_custom_object(
                group=CRD_GROUP,
                version=CRD_VERSION,
                namespace=ns,
                plural=CRD_PLURAL,
                _request_timeout=K8S_TIMEOUT,
            )
            all_items = [item for item in (raw or {}).get("items") or [] if isinstance(item, dict)]
            truncated = len(all_items) > MAX_MODELS
            crs = all_items[:MAX_MODELS]

        reports = [drift_report_for_model(cr) for cr in crs]
        drifted = [r for r in reports if r["health"] == "drifted" or r["drifted_bindings"]]
        invalid = [r for r in reports if r["health"] == "invalid"]
        healthy = [r for r in reports if r["health"] == "ready"]

        next_steps: list[str] = []
        if drifted:
            sample = drifted[0]["name"]
            next_steps.append(
                f"get_semantic_model_events(name={sample!r}, namespace={ns!r}) to review drift "
                "events from the operator"
            )
            next_steps.append(
                f"update_semantic_model(name={sample!r}, namespace={ns!r}, ...) to preview "
                "updated dataset bindings"
            )
        elif invalid:
            sample = invalid[0]["name"]
            next_steps.append(
                f"get_semantic_model_events(name={sample!r}, namespace={ns!r}) to diagnose "
                "validation or view failures"
            )

        data: dict[str, Any] = {
            "namespace": ns,
            "total_models": len(reports),
            "healthy_count": len(healthy),
            "drifted_count": len(drifted),
            "invalid_count": len(invalid),
            "models": reports,
            "truncated": truncated,
        }
        if next_steps:
            data["next_steps"] = next_steps
        return ToolResponse(data=data).model_dump()
    except Exception as e:
        target = f"SemanticModel '{name}'" if name else f"SemanticModels in namespace '{ns}'"
        return semantic_k8s_error(e, f"check drift for {target}").model_dump()


def get_semantic_model_events(
    name: str,
    limit: int = MAX_EVENTS,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Get Kubernetes events for a ``SemanticModel`` resource.

    Useful for diagnosing schema validation failures, drift alerts, ConfigMap publication
    issues, or SQL view reconciliation errors reported by the Semantic Operator.

    Args:
        name: ``SemanticModel`` resource name.
        limit: Maximum number of events to return (1 to 200). Defaults to 50.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing ``events`` sorted newest-first, ``total``, and ``namespace``.
    """
    name_err = validate_k8s_name(name, "name")
    if name_err is not None:
        return name_err.model_dump()

    limit_err = validate_limit(limit)
    if limit_err is not None:
        return limit_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        core_api = get_core_v1_api()
        event_list = core_api.list_namespaced_event(
            namespace=ns,
            field_selector=f"involvedObject.name={name},involvedObject.kind={CRD_KIND}",
            _request_timeout=K8S_TIMEOUT,
        )
        raw_events = getattr(event_list, "items", None) or []
        events = [event_to_dict(ev) for ev in raw_events]
        events.sort(
            key=lambda e: str(e.get("last_timestamp") or e.get("first_timestamp") or ""),
            reverse=True,
        )
        total = len(events)
        return ToolResponse(
            data={
                "name": name,
                "namespace": ns,
                "events": events[:limit],
                "total": total,
                "truncated": total > limit,
            }
        ).model_dump()
    except Exception as e:
        return semantic_k8s_error(
            e, f"get events for SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()
