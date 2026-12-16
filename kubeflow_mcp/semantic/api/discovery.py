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

"""Discovery tools for Kubeflow Semantic Operator ``SemanticModel`` resources."""

from typing import Any

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, ToolResponse
from kubeflow_mcp.common.utils import K8S_TIMEOUT, get_custom_objects_api
from kubeflow_mcp.core.security import validate_k8s_name
from kubeflow_mcp.semantic.api._common import (
    CRD_GROUP,
    CRD_PLURAL,
    CRD_VERSION,
    resolve_namespace,
    semantic_k8s_error,
    validate_limit,
)
from kubeflow_mcp.semantic.types import (
    HEALTH_STATES,
    semantic_model_summary,
    semantic_model_to_dict,
)


def list_semantic_models(
    status: str | None = None,
    limit: int = 50,
    namespace: str | None = None,
) -> dict[str, Any]:
    """List ``SemanticModel`` resources in a namespace with reconciliation status.

    Args:
        status: Optional health filter: ``ready``, ``drifted``, ``invalid``, or ``pending``.
        limit: Maximum number of models to return (1 to 200). Defaults to 50.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing ``models`` (name, model_version, dataset/metric counts,
        validation/publish/view/drift flags, health), ``total``, ``truncated``, and ``namespace``.
    """
    normalized_status = status.strip().lower() if isinstance(status, str) else status
    if normalized_status is not None and normalized_status not in HEALTH_STATES:
        return ToolError(
            error=f"Unsupported status '{status}'",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"supported_statuses": sorted(HEALTH_STATES)},
        ).model_dump()

    limit_err = validate_limit(limit)
    if limit_err is not None:
        return limit_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        api = get_custom_objects_api()
        raw = api.list_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=ns,
            plural=CRD_PLURAL,
            _request_timeout=K8S_TIMEOUT,
        )
        items = (raw or {}).get("items") or []
        summaries = [semantic_model_summary(item) for item in items if isinstance(item, dict)]
        if normalized_status is not None:
            summaries = [m for m in summaries if m["health"] == normalized_status]
        total = len(summaries)
        models = summaries[:limit]
        return ToolResponse(
            data={
                "models": models,
                "total": total,
                "truncated": total > limit,
                "namespace": ns,
            }
        ).model_dump()
    except Exception as e:
        return semantic_k8s_error(e, f"list SemanticModels in namespace '{ns}'").model_dump()


def get_semantic_model(name: str, namespace: str | None = None) -> dict[str, Any]:
    """Get full details of one ``SemanticModel`` resource.

    Args:
        name: ``SemanticModel`` resource name.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing connection, datasets, metrics, relationships, governance
        role summaries, governed SQL views, physical table bindings, conditions, and ``next_steps``.
    """
    name_err = validate_k8s_name(name, "name")
    if name_err is not None:
        return name_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        api = get_custom_objects_api()
        cr = api.get_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=ns,
            plural=CRD_PLURAL,
            name=name,
            _request_timeout=K8S_TIMEOUT,
        )
        data = semantic_model_to_dict(cr if isinstance(cr, dict) else {})
        health = data.get("health")
        ossie_name = data.get("ossie_name") or name
        if health == "drifted":
            data["next_steps"] = [
                f"check_semantic_drift(name={name!r}, namespace={ns!r}) to inspect drifted dataset bindings",
                f"get_semantic_model_events(name={name!r}, namespace={ns!r}) to review operator warnings",
            ]
        elif health == "invalid":
            data["next_steps"] = [
                f"get_semantic_model_events(name={name!r}, namespace={ns!r}) to inspect validation or compile errors",
                f"update_semantic_model(name={name!r}, namespace={ns!r}, ...) to preview a fix",
            ]
        elif health == "ready":
            data["next_steps"] = [
                f"list_semantic_metrics(model={ossie_name!r}) to discover certified metrics",
                f"list_semantic_dimensions(model={ossie_name!r}) to inspect group-by dimensions",
            ]
        else:
            data["next_steps"] = [
                f"get_semantic_model(name={name!r}, namespace={ns!r}) again to follow reconciliation"
            ]
        return ToolResponse(data=data).model_dump()
    except Exception as e:
        return semantic_k8s_error(e, f"get SemanticModel '{name}' in namespace '{ns}'").model_dump()
