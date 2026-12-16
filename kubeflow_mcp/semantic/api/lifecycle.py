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

"""Lifecycle tools (create, update, delete) for ``SemanticModel`` resources."""

import copy
from typing import Any

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import PreviewResponse, ToolError, ToolResponse
from kubeflow_mcp.common.utils import (
    K8S_WRITE_TIMEOUT,
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    get_custom_objects_api,
)
from kubeflow_mcp.core.security import validate_k8s_name
from kubeflow_mcp.semantic.api._common import (
    CRD_API_VERSION,
    CRD_GROUP,
    CRD_KIND,
    CRD_PLURAL,
    CRD_VERSION,
    get_authorized_semantic_model,
    resolve_namespace,
    semantic_k8s_error,
    validate_confirmed,
)
from kubeflow_mcp.semantic.types import semantic_model_summary


def _validate_connection(connection: Any) -> ToolError | None:
    if not isinstance(connection, dict):
        return ToolError(
            error="connection must be an object with 'catalog' and 'database'",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    for required in ("catalog", "database"):
        val = connection.get(required)
        if not isinstance(val, str) or not val.strip():
            return ToolError(
                error=f"connection.{required} must be a non-empty string",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    view_db = connection.get("viewDatabase")
    if view_db is not None and (not isinstance(view_db, str) or not view_db.strip()):
        return ToolError(
            error="connection.viewDatabase must be a non-empty string when provided",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    return None


def _validate_ossie(ossie: Any) -> ToolError | None:
    if not isinstance(ossie, dict):
        return ToolError(
            error="ossie must be an Apache Ossie semantic model object",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    model_name = ossie.get("name")
    if not isinstance(model_name, str) or not model_name.strip():
        return ToolError(
            error="ossie.name must be a non-empty string",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    datasets = ossie.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        return ToolError(
            error="ossie.datasets must be a non-empty list of dataset definitions",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    for idx, ds in enumerate(datasets):
        if not isinstance(ds, dict):
            return ToolError(
                error=f"ossie.datasets[{idx}] must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        for field in ("name", "source"):
            val = ds.get(field)
            if not isinstance(val, str) or not val.strip():
                return ToolError(
                    error=f"ossie.datasets[{idx}].{field} must be a non-empty string",
                    error_code=ErrorCode.VALIDATION_ERROR,
                )
    for list_field in ("metrics", "relationships", "custom_extensions"):
        val = ossie.get(list_field)
        if val is not None and (
            not isinstance(val, list) or any(not isinstance(item, dict) for item in val)
        ):
            return ToolError(
                error=f"ossie.{list_field} must be a list of objects",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    return None


def _validate_extensions(
    governance: Any,
    views: Any,
    joins: Any,
    metric_constraints: Any,
) -> ToolError | None:
    if governance is not None:
        if not isinstance(governance, dict):
            return ToolError(
                error="governance must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        roles = governance.get("roles")
        if not isinstance(roles, list) or any(not isinstance(r, dict) for r in roles):
            return ToolError(
                error="governance.roles is required and must be a list of role policy objects",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    for field_name, val in (
        ("views", views),
        ("joins", joins),
        ("metric_constraints", metric_constraints),
    ):
        if val is not None and (
            not isinstance(val, list) or any(not isinstance(item, dict) for item in val)
        ):
            return ToolError(
                error=f"{field_name} must be a list of objects",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    return None


def _build_spec(
    connection: dict[str, Any] | None,
    ossie: dict[str, Any] | None,
    governance: dict[str, Any] | None,
    views: list[dict[str, Any]] | None,
    joins: list[dict[str, Any]] | None,
    metric_constraints: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    if connection is not None:
        spec["connection"] = connection
    if ossie is not None:
        spec["ossie"] = ossie
    if governance is not None:
        spec["governance"] = governance
    if views is not None:
        spec["views"] = views
    if joins is not None:
        spec["joins"] = joins
    if metric_constraints is not None:
        spec["metricConstraints"] = metric_constraints
    return spec


def create_semantic_model(
    name: str,
    connection: dict[str, Any],
    ossie: dict[str, Any],
    governance: dict[str, Any] | None = None,
    views: list[dict[str, Any]] | None = None,
    joins: list[dict[str, Any]] | None = None,
    metric_constraints: list[dict[str, Any]] | None = None,
    namespace: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Create a Kubeflow Semantic Operator ``SemanticModel`` custom resource.

    Preview first (``confirmed=False``), then pass ``confirmed=True`` to create the CR
    with the ``kubeflow-mcp/managed-by=mcp`` ownership label.

    Args:
        name: Kubernetes name for the ``SemanticModel`` CR.
        connection: Query-engine catalog binding (``{"catalog": "...", "database": "..."}``).
        ossie: Apache Ossie semantic model block (``name``, ``datasets``, optional ``metrics``
            and ``relationships``). Operator extensions stay outside ``ossie``.
        governance: Optional compile-time access policy (``defaultRole``, ``roles``, ``external``).
        views: Optional governed SQL view definitions.
        joins: Optional relationship join-type overrides.
        metric_constraints: Optional metric-to-dimension grain constraints.
        namespace: K8s namespace. Uses the configured default when omitted.
        confirmed: Must be ``True`` to create the CR; defaults to ``False`` (preview).

    Returns:
        dict: ``PreviewResponse`` when ``confirmed=False``, or ``ToolResponse`` with the
        created ``SemanticModel`` summary when ``confirmed=True``.
    """
    confirmed_err = validate_confirmed(confirmed)
    if confirmed_err is not None:
        return confirmed_err.model_dump()

    name_err = validate_k8s_name(name, "name")
    if name_err is not None:
        return name_err.model_dump()

    for err in (
        _validate_connection(connection),
        _validate_ossie(ossie),
        _validate_extensions(governance, views, joins, metric_constraints),
    ):
        if err is not None:
            return err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    spec = _build_spec(connection, ossie, governance, views, joins, metric_constraints)
    manifest: dict[str, Any] = {
        "apiVersion": CRD_API_VERSION,
        "kind": CRD_KIND,
        "metadata": {
            "name": name,
            "namespace": ns,
            "labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE},
        },
        "spec": spec,
    }

    if not confirmed:
        roles = (governance or {}).get("roles") or []
        return PreviewResponse(
            message=(
                f"Preview: will create SemanticModel '{name}' in namespace '{ns}'. "
                "Set confirmed=True to execute."
            ),
            config={
                "action": "create_semantic_model",
                "name": name,
                "namespace": ns,
                "ossie_name": ossie["name"],
                "connection": connection,
                "dataset_names": [ds["name"] for ds in ossie["datasets"]],
                "metric_names": [m.get("name") for m in (ossie.get("metrics") or [])],
                "view_count": len(views or []),
                "role_names": [r.get("name") for r in roles if isinstance(r, dict)],
                "labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE},
            },
        ).model_dump()

    try:
        api = get_custom_objects_api()
        created = api.create_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=ns,
            plural=CRD_PLURAL,
            body=manifest,
            _request_timeout=K8S_WRITE_TIMEOUT,
        )
        summary = semantic_model_summary(created if isinstance(created, dict) else manifest)
        return ToolResponse(data={"created": True, "model": summary}).model_dump()
    except Exception as e:
        return semantic_k8s_error(
            e, f"create SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()


def _normalize_view_database(connection: dict[str, Any] | None) -> str | None:
    """Return an explicit ``viewDatabase`` string or ``None`` when omitted (operator default)."""
    if not isinstance(connection, dict):
        return None
    raw = connection.get("viewDatabase")
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    return None


def _check_view_database_migration(
    name: str,
    current_dict: dict[str, Any],
    connection: dict[str, Any] | None,
    views: list[dict[str, Any]] | None,
) -> ToolError | None:
    """Prevent silently changing ``viewDatabase`` while governed views remain declared.

    The operator's default view database is cluster-configurable (not necessarily
    ``semantic_views``), so transitions between omitted and explicit ``viewDatabase``
    values are rejected conservatively whenever governed views remain declared.
    Omitted-to-omitted and explicit-equal updates are preserved.
    """
    current_spec = current_dict.get("spec") or {}
    effective_views_after = views if views is not None else (current_spec.get("views") or [])
    if connection is None or not effective_views_after:
        return None
    old_view_db = _normalize_view_database(current_spec.get("connection"))
    new_view_db = _normalize_view_database(connection)
    if old_view_db == new_view_db:
        return None
    old_desc = f"'{old_view_db}'" if old_view_db else "the operator default (omitted)"
    new_desc = f"'{new_view_db}'" if new_view_db else "the operator default (omitted)"
    preserve_hint = (
        f"Preserve viewDatabase='{old_view_db}' in connection"
        if old_view_db
        else "Keep viewDatabase omitted in connection"
    )
    return ToolError(
        error=(
            f"Cannot change connection.viewDatabase from {old_desc} to "
            f"{new_desc} while governed views are declared on SemanticModel '{name}'"
        ),
        error_code=ErrorCode.VALIDATION_ERROR,
        hint=(
            f"{preserve_hint}, or remove views (views=[]) first so the operator "
            "drops old views before migrating"
        ),
    )


def _removed_view_names(
    current_dict: dict[str, Any], views: list[dict[str, Any]] | None
) -> list[str]:
    """Return sorted names of governed views that would be dropped by replacing ``views``."""
    if views is None:
        return []
    old_names = {
        v["name"]
        for v in ((current_dict.get("spec") or {}).get("views") or [])
        if isinstance(v, dict) and isinstance(v.get("name"), str)
    }
    new_names = {v["name"] for v in views if isinstance(v, dict) and isinstance(v.get("name"), str)}
    return sorted(old_names - new_names)


def _build_update_preview(
    name: str,
    namespace: str,
    current_dict: dict[str, Any],
    current_summary: dict[str, Any],
    patch_spec: dict[str, Any],
    views: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    preview_config: dict[str, Any] = {
        "action": "update_semantic_model",
        "name": name,
        "namespace": namespace,
        "current_model_version": current_summary["model_version"],
        "current_health": current_summary["health"],
        "changed_fields": sorted(patch_spec),
    }
    removed_views = _removed_view_names(current_dict, views)
    if removed_views:
        preview_config["removed_views"] = removed_views
    return PreviewResponse(
        message=(
            f"Preview: will update SemanticModel '{name}' in namespace '{namespace}' "
            f"(replacing fields: {', '.join(sorted(patch_spec))}). "
            "Set confirmed=True to execute."
        ),
        config=preview_config,
    ).model_dump()


def _build_replacement_manifest(
    current_dict: dict[str, Any], patch_spec: dict[str, Any]
) -> dict[str, Any]:
    """Replace supplied top-level spec blocks while preserving untouched blocks and RV."""
    replacement = copy.deepcopy(current_dict)
    replacement.setdefault("apiVersion", CRD_API_VERSION)
    replacement.setdefault("kind", CRD_KIND)
    replacement_spec = dict(replacement.get("spec") or {})
    for key, value in patch_spec.items():
        replacement_spec[key] = copy.deepcopy(value)
    replacement["spec"] = replacement_spec
    replacement.pop("status", None)
    return replacement


def update_semantic_model(
    name: str,
    connection: dict[str, Any] | None = None,
    ossie: dict[str, Any] | None = None,
    governance: dict[str, Any] | None = None,
    views: list[dict[str, Any]] | None = None,
    joins: list[dict[str, Any]] | None = None,
    metric_constraints: list[dict[str, Any]] | None = None,
    namespace: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Update an existing ``SemanticModel`` custom resource.

    Non-admin personas may only update ``SemanticModel`` resources created by
    ``kubeflow-mcp`` (carrying ``kubeflow-mcp/managed-by=mcp``). Preview first
    (``confirmed=False``), then pass ``confirmed=True`` to apply the patch.

    Args:
        name: ``SemanticModel`` resource name.
        connection: Replacement connection block, if changing.
        ossie: Replacement Apache Ossie model block, if changing.
        governance: Replacement governance policy block, if changing.
        views: Replacement governed SQL views list, if changing.
        joins: Replacement join-type overrides list, if changing.
        metric_constraints: Replacement metric-constraint list, if changing.
        namespace: K8s namespace. Uses the configured default when omitted.
        confirmed: Must be ``True`` to patch the CR; defaults to ``False`` (preview).

    Returns:
        dict: ``PreviewResponse`` when ``confirmed=False``, or ``ToolResponse`` with the
        updated ``SemanticModel`` summary when ``confirmed=True``.
    """
    confirmed_err = validate_confirmed(confirmed)
    if confirmed_err is not None:
        return confirmed_err.model_dump()

    name_err = validate_k8s_name(name, "name")
    if name_err is not None:
        return name_err.model_dump()

    patch_spec = _build_spec(connection, ossie, governance, views, joins, metric_constraints)
    if not patch_spec:
        return ToolError(
            error=(
                "Provide at least one field to update: connection, ossie, governance, "
                "views, joins, or metric_constraints"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    if connection is not None:
        err = _validate_connection(connection)
        if err is not None:
            return err.model_dump()
    if ossie is not None:
        err = _validate_ossie(ossie)
        if err is not None:
            return err.model_dump()
    ext_err = _validate_extensions(governance, views, joins, metric_constraints)
    if ext_err is not None:
        return ext_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        api = get_custom_objects_api()
    except Exception as e:
        return semantic_k8s_error(
            e, f"update SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()

    current_dict, auth_err = get_authorized_semantic_model(name, ns, action="updated", api=api)
    if auth_err is not None or current_dict is None:
        assert auth_err is not None
        return auth_err.model_dump()

    view_db_err = _check_view_database_migration(name, current_dict, connection, views)
    if view_db_err is not None:
        return view_db_err.model_dump()

    current_summary = semantic_model_summary(current_dict)

    if not confirmed:
        return _build_update_preview(name, ns, current_dict, current_summary, patch_spec, views)

    replacement = _build_replacement_manifest(current_dict, patch_spec)

    try:
        updated = api.replace_namespaced_custom_object(
            group=CRD_GROUP,
            version=CRD_VERSION,
            namespace=ns,
            plural=CRD_PLURAL,
            name=name,
            body=replacement,
            _request_timeout=K8S_WRITE_TIMEOUT,
        )
        summary = semantic_model_summary(updated if isinstance(updated, dict) else replacement)
        return ToolResponse(
            data={
                "updated": True,
                "changed_fields": sorted(patch_spec),
                "model": summary,
            }
        ).model_dump()
    except Exception as e:
        return semantic_k8s_error(
            e, f"update SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()


def delete_semantic_model(
    name: str,
    namespace: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Delete a ``SemanticModel`` custom resource permanently.

    Deleting the CR causes the Semantic Operator to clean up its published ConfigMap
    and any owned governed SQL views. Non-admin personas may only delete resources
    created by ``kubeflow-mcp``. Preview first (``confirmed=False``), then pass
    ``confirmed=True`` to execute.

    Args:
        name: ``SemanticModel`` resource name.
        namespace: K8s namespace. Uses the configured default when omitted.
        confirmed: Must be ``True`` to delete the CR; defaults to ``False`` (preview).

    Returns:
        dict: ``PreviewResponse`` when ``confirmed=False``, or ``ToolResponse`` confirming
        deletion when ``confirmed=True``.
    """
    confirmed_err = validate_confirmed(confirmed)
    if confirmed_err is not None:
        return confirmed_err.model_dump()

    name_err = validate_k8s_name(name, "name")
    if name_err is not None:
        return name_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None or ns is None:
        assert ns_err is not None
        return ns_err.model_dump()

    try:
        api = get_custom_objects_api()
    except Exception as e:
        return semantic_k8s_error(
            e, f"delete SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()

    current_dict, auth_err = get_authorized_semantic_model(name, ns, action="deleted", api=api)
    if auth_err is not None or current_dict is None:
        assert auth_err is not None
        return auth_err.model_dump()

    if not confirmed:
        return PreviewResponse(
            message=(
                f"Preview: will permanently delete SemanticModel '{name}' in namespace '{ns}' "
                "(operator will remove its published ConfigMap and owned SQL views). "
                "Set confirmed=True to execute."
            ),
            config={
                "action": "delete_semantic_model",
                "name": name,
                "namespace": ns,
                "destructive": True,
            },
        ).model_dump()

    # Bind deletion to the exact UID and resourceVersion that passed ownership checks so
    # a concurrent replacement or label removal causes Kubernetes to reject with 409 Conflict.
    meta = current_dict.get("metadata") or {}
    preconditions: dict[str, str] = {}
    if meta.get("uid"):
        preconditions["uid"] = str(meta["uid"])
    if meta.get("resourceVersion"):
        preconditions["resourceVersion"] = str(meta["resourceVersion"])
    delete_kwargs: dict[str, Any] = {
        "group": CRD_GROUP,
        "version": CRD_VERSION,
        "namespace": ns,
        "plural": CRD_PLURAL,
        "name": name,
        "_request_timeout": K8S_WRITE_TIMEOUT,
    }
    if preconditions:
        delete_kwargs["body"] = {
            "apiVersion": "v1",
            "kind": "DeleteOptions",
            "preconditions": preconditions,
        }

    try:
        api.delete_namespaced_custom_object(**delete_kwargs)
        return ToolResponse(data={"deleted": True, "name": name, "namespace": ns}).model_dump()
    except Exception as e:
        return semantic_k8s_error(
            e, f"delete SemanticModel '{name}' in namespace '{ns}'"
        ).model_dump()
