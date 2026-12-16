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

"""Serialization helpers for Kubeflow Semantic Operator resources."""

from typing import Any

from kubeflow_mcp.common.utils import MCP_MANAGED_LABEL, MCP_MANAGED_VALUE

# Bounding limits keep responses predictable even for large warehouse models.
MAX_MODELS = 100
MAX_ITEMS_PER_SECTION = 50
MAX_EVENTS = 50

# Condition types maintained by the SemanticModel controller (semantic.ossie.io/v1alpha1).
CONDITION_VALIDATED = "Validated"
CONDITION_COMPILED = "Compiled"
CONDITION_PUBLISHED = "Published"
CONDITION_DRIFT_DETECTED = "DriftDetected"
CONDITION_VIEWS_READY = "ViewsReady"

HEALTH_STATES = frozenset({"ready", "drifted", "invalid", "pending"})


def _iso(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _condition_bool(conditions: dict[str, dict[str, Any]], cond_type: str) -> bool | None:
    entry = conditions.get(cond_type)
    if not entry:
        return None
    status = entry.get("status")
    if status == "True":
        return True
    if status == "False":
        return False
    return None


def condition_map(cr: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index a SemanticModel CR's ``status.conditions`` by condition type."""
    raw_conditions = (cr.get("status") or {}).get("conditions") or []
    result: dict[str, dict[str, Any]] = {}
    for cond in raw_conditions:
        if not isinstance(cond, dict):
            continue
        cond_type = cond.get("type")
        if not cond_type:
            continue
        entry: dict[str, Any] = {
            "status": cond.get("status"),
            "reason": cond.get("reason"),
            "message": cond.get("message"),
            "last_transition_time": _iso(cond.get("lastTransitionTime")),
        }
        if "observedGeneration" in cond:
            entry["observed_generation"] = cond.get("observedGeneration")
        result[str(cond_type)] = entry
    return result


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_reconciled(
    generation: Any,
    observed_generation: Any,
    conditions: dict[str, dict[str, Any]],
    *,
    has_views: bool,
) -> bool | None:
    """Determine whether status reflects the CR's current ``metadata.generation``."""
    if not _is_int(generation):
        return None
    if not _is_int(observed_generation) or observed_generation != generation:
        return False
    check_types = (
        (CONDITION_PUBLISHED, CONDITION_VIEWS_READY) if has_views else (CONDITION_PUBLISHED,)
    )
    for cond_type in check_types:
        cond = conditions.get(cond_type)
        if not cond or "observed_generation" not in cond:
            continue
        cond_gen = cond.get("observed_generation")
        if not _is_int(cond_gen) or cond_gen != generation:
            return False
    return True


def classify_model_health(
    validated: bool | None,
    compiled: bool | None,
    published: bool | None,
    drift_detected: bool | None,
    views_ready: bool | None,
    *,
    has_views: bool = False,
    reconciled: bool | None = None,
) -> str:
    """Summarize condition flags into one of: ready, drifted, invalid, pending.

    When ``reconciled`` is ``False`` (``status.observedGeneration`` does not match
    ``metadata.generation``), older conditions are never reported as ``ready``.
    When ``has_views`` is ``True``, ``ViewsReady`` must explicitly be ``True``
    before the model counts as ``ready``.
    """
    if reconciled is False:
        return "pending"
    if validated is False or compiled is False:
        return "invalid"
    if drift_detected is True:
        return "drifted"
    if published is False or views_ready is False:
        return "invalid"
    if published is True:
        if has_views:
            return "ready" if views_ready is True else "pending"
        return "ready"
    return "pending"


def semantic_model_summary(cr: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``SemanticModel`` CR dict into a concise summary dict."""
    meta = cr.get("metadata") or {}
    labels = meta.get("labels") or {}
    spec = cr.get("spec") or {}
    connection = spec.get("connection") or {}
    ossie = spec.get("ossie") or {}
    governance = spec.get("governance") or {}
    status = cr.get("status") or {}
    conditions = condition_map(cr)

    validated = _condition_bool(conditions, CONDITION_VALIDATED)
    compiled = _condition_bool(conditions, CONDITION_COMPILED)
    published = _condition_bool(conditions, CONDITION_PUBLISHED)
    drift_detected = _condition_bool(conditions, CONDITION_DRIFT_DETECTED)
    views_ready = _condition_bool(conditions, CONDITION_VIEWS_READY)

    views = spec.get("views") or []
    has_views = len(views) > 0
    generation = meta.get("generation")
    observed_generation = status.get("observedGeneration")
    reconciled = _is_reconciled(generation, observed_generation, conditions, has_views=has_views)

    return {
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "ossie_name": ossie.get("name"),
        "catalog": connection.get("catalog"),
        "database": connection.get("database"),
        "model_version": status.get("modelVersion"),
        "generation": generation,
        "observed_generation": observed_generation,
        "reconciled": reconciled,
        "published_configmap": status.get("publishedConfigMap"),
        "managed_by_mcp": labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE,
        "created_at": _iso(meta.get("creationTimestamp")),
        "dataset_count": len(ossie.get("datasets") or []),
        "metric_count": len(ossie.get("metrics") or []),
        "relationship_count": len(ossie.get("relationships") or []),
        "view_count": len(views),
        "role_count": len(governance.get("roles") or []),
        "validated": validated,
        "compiled": compiled,
        "published": published,
        "drift_detected": drift_detected,
        "views_ready": views_ready,
        "health": classify_model_health(
            validated,
            compiled,
            published,
            drift_detected,
            views_ready,
            has_views=has_views,
            reconciled=reconciled,
        ),
    }


def semantic_model_to_dict(cr: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``SemanticModel`` CR dict into a detailed, bounded response dict."""
    data = semantic_model_summary(cr)
    spec = cr.get("spec") or {}
    connection = spec.get("connection") or {}
    ossie = spec.get("ossie") or {}
    governance = spec.get("governance")
    status = cr.get("status") or {}

    truncated = False

    raw_datasets = ossie.get("datasets") or []
    if len(raw_datasets) > MAX_ITEMS_PER_SECTION:
        truncated = True
    datasets: list[dict[str, Any]] = []
    for ds in raw_datasets[:MAX_ITEMS_PER_SECTION]:
        if not isinstance(ds, dict):
            continue
        fields = ds.get("fields") or []
        dim_names = [
            f.get("name")
            for f in fields
            if isinstance(f, dict) and f.get("dimension") is not None and f.get("name")
        ]
        if len(dim_names) > MAX_ITEMS_PER_SECTION:
            truncated = True
        datasets.append(
            {
                "name": ds.get("name"),
                "source": ds.get("source"),
                "description": ds.get("description"),
                "primary_key": ds.get("primary_key") or [],
                "field_count": len(fields),
                "dimensions": dim_names[:MAX_ITEMS_PER_SECTION],
            }
        )

    raw_metrics = ossie.get("metrics") or []
    if len(raw_metrics) > MAX_ITEMS_PER_SECTION:
        truncated = True
    metrics = [
        {"name": m.get("name"), "description": m.get("description")}
        for m in raw_metrics[:MAX_ITEMS_PER_SECTION]
        if isinstance(m, dict)
    ]

    raw_rels = ossie.get("relationships") or []
    if len(raw_rels) > MAX_ITEMS_PER_SECTION:
        truncated = True
    relationships = [
        {
            "name": r.get("name"),
            "from": r.get("from"),
            "to": r.get("to"),
            "from_columns": r.get("from_columns") or [],
            "to_columns": r.get("to_columns") or [],
        }
        for r in raw_rels[:MAX_ITEMS_PER_SECTION]
        if isinstance(r, dict)
    ]

    raw_views = spec.get("views") or []
    if len(raw_views) > MAX_ITEMS_PER_SECTION:
        truncated = True
    views = [
        {
            "name": v.get("name"),
            "metrics": v.get("metrics") or [],
            "dimensions": v.get("dimensions") or [],
            "time_grain": v.get("timeGrain"),
            "role": v.get("role"),
        }
        for v in raw_views[:MAX_ITEMS_PER_SECTION]
        if isinstance(v, dict)
    ]

    gov_summary: dict[str, Any] | None = None
    if isinstance(governance, dict):
        raw_roles = governance.get("roles") or []
        if len(raw_roles) > MAX_ITEMS_PER_SECTION:
            truncated = True
        gov_summary = {
            "default_role": governance.get("defaultRole"),
            "external_provider": (governance.get("external") or {}).get("providerRef")
            if isinstance(governance.get("external"), dict)
            else None,
            "roles": [
                {
                    "name": role.get("name"),
                    "allow_metrics": role.get("allowMetrics") or [],
                    "deny_fields_count": len(role.get("denyFields") or []),
                    "row_filters_count": len(role.get("rowFilters") or []),
                }
                for role in raw_roles[:MAX_ITEMS_PER_SECTION]
                if isinstance(role, dict)
            ],
        }

    raw_bindings = status.get("bindings") or []
    if len(raw_bindings) > MAX_ITEMS_PER_SECTION:
        truncated = True
    bindings = [
        {
            "dataset": b.get("dataset"),
            "table": b.get("table"),
            "drift": b.get("drift"),
        }
        for b in raw_bindings[:MAX_ITEMS_PER_SECTION]
        if isinstance(b, dict)
    ]

    data.update(
        {
            "description": ossie.get("description"),
            "connection": {
                "catalog": connection.get("catalog"),
                "database": connection.get("database"),
                "view_database": connection.get("viewDatabase"),
            },
            "datasets": datasets,
            "metrics": metrics,
            "relationships": relationships,
            "views": views,
            "governance": gov_summary,
            "bindings": bindings,
            "conditions": condition_map(cr),
            "truncated": truncated,
        }
    )
    return data


def drift_report_for_model(cr: dict[str, Any]) -> dict[str, Any]:
    """Build a focused drift and health diagnostic entry for one ``SemanticModel``."""
    summary = semantic_model_summary(cr)
    conditions = condition_map(cr)
    bindings = (cr.get("status") or {}).get("bindings") or []

    drifted_bindings = [
        {
            "dataset": b.get("dataset"),
            "table": b.get("table"),
            "drift": b.get("drift"),
        }
        for b in bindings
        if isinstance(b, dict) and b.get("drift")
    ]

    failing_conditions: dict[str, dict[str, Any]] = {}
    for cond_type, cond in conditions.items():
        status_val = cond.get("status")
        if cond_type == CONDITION_DRIFT_DETECTED and status_val == "True":
            failing_conditions[cond_type] = cond
        elif cond_type != CONDITION_DRIFT_DETECTED and status_val == "False":
            failing_conditions[cond_type] = cond

    return {
        "name": summary["name"],
        "namespace": summary["namespace"],
        "model_version": summary["model_version"],
        "generation": summary["generation"],
        "observed_generation": summary["observed_generation"],
        "reconciled": summary["reconciled"],
        "health": summary["health"],
        "validated": summary["validated"],
        "compiled": summary["compiled"],
        "published": summary["published"],
        "drift_detected": summary["drift_detected"],
        "views_ready": summary["views_ready"],
        "drifted_bindings": drifted_bindings,
        "failing_conditions": failing_conditions,
    }


def event_to_dict(event: Any) -> dict[str, Any]:
    """Convert a Kubernetes CoreV1Event object into a JSON-safe dict."""
    source = getattr(event, "source", None)
    series = getattr(event, "series", None)
    count = getattr(event, "count", None)
    if count is None:
        count = getattr(series, "count", None)
    last_ts = (
        getattr(series, "last_observed_time", None)
        or getattr(event, "last_timestamp", None)
        or getattr(event, "event_time", None)
    )
    return {
        "type": getattr(event, "type", None),
        "reason": getattr(event, "reason", None),
        "message": getattr(event, "message", None),
        "count": count,
        "first_timestamp": _iso(
            getattr(event, "first_timestamp", None) or getattr(event, "event_time", None)
        ),
        "last_timestamp": _iso(last_ts),
        "source": getattr(source, "component", None),
    }


__all__ = [
    "CONDITION_COMPILED",
    "CONDITION_DRIFT_DETECTED",
    "CONDITION_PUBLISHED",
    "CONDITION_VALIDATED",
    "CONDITION_VIEWS_READY",
    "HEALTH_STATES",
    "MAX_EVENTS",
    "MAX_ITEMS_PER_SECTION",
    "MAX_MODELS",
    "classify_model_health",
    "condition_map",
    "drift_report_for_model",
    "event_to_dict",
    "semantic_model_summary",
    "semantic_model_to_dict",
]
