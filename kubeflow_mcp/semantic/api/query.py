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

"""Query-plane REST bridge tools for the Kubeflow Semantic Operator server.

All tools in this module require ``KUBEFLOW_MCP_SEMANTIC_SERVER_URL`` to be configured
on the MCP server host. The LLM selects certified metrics and dimensions; the Semantic
Server deterministically compiles and governs the SQL.
"""

import json
from typing import Any
from urllib.parse import quote

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, ToolResponse
from kubeflow_mcp.semantic.api._common import (
    ALLOWED_FILTER_OPS,
    ALLOWED_METRIC_FILTER_OPS,
    ALLOWED_SORT_DIRECTIONS,
    ALLOWED_TIME_GRAINS,
    MAX_QUERY_CHARS,
    MAX_QUERY_ROWS,
    semantic_server_request,
    validate_limit,
    validate_model_name,
)


def _validate_filters(filters: Any) -> tuple[list[dict[str, Any]] | None, ToolError | None]:
    if not isinstance(filters, list):
        return None, ToolError(
            error="filters must be a list of filter objects",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    wire_filters: list[dict[str, Any]] = []
    for idx, flt in enumerate(filters):
        if not isinstance(flt, dict):
            return None, ToolError(
                error=f"filters[{idx}] must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        field = flt.get("field")
        op = flt.get("op")
        if not isinstance(field, str) or not field.strip():
            return None, ToolError(
                error=f"filters[{idx}].field must be a non-empty string",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        norm_op = op.strip().upper() if isinstance(op, str) else ""
        if norm_op not in ALLOWED_FILTER_OPS:
            return None, ToolError(
                error=f"filters[{idx}].op '{op}' is not supported",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={"supported_ops": sorted(ALLOWED_FILTER_OPS)},
            )
        entry: dict[str, Any] = {"field": field.strip(), "op": norm_op}
        if "value" in flt and flt["value"] is not None:
            entry["value"] = flt["value"]
        if "values" in flt and flt["values"] is not None:
            if not isinstance(flt["values"], list):
                return None, ToolError(
                    error=f"filters[{idx}].values must be a list",
                    error_code=ErrorCode.VALIDATION_ERROR,
                )
            entry["values"] = flt["values"]
        wire_filters.append(entry)
    return wire_filters, None


def _validate_metric_filters(
    metric_filters: Any,
) -> tuple[list[dict[str, Any]] | None, ToolError | None]:
    if not isinstance(metric_filters, list):
        return None, ToolError(
            error="metric_filters must be a list of metric filter objects",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    wire_mfilters: list[dict[str, Any]] = []
    for idx, mflt in enumerate(metric_filters):
        if not isinstance(mflt, dict):
            return None, ToolError(
                error=f"metric_filters[{idx}] must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        metric_name = mflt.get("metric")
        op = mflt.get("op")
        if not isinstance(metric_name, str) or not metric_name.strip():
            return None, ToolError(
                error=f"metric_filters[{idx}].metric must be a non-empty string",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        norm_op = op.strip().upper() if isinstance(op, str) else ""
        if norm_op not in ALLOWED_METRIC_FILTER_OPS:
            return None, ToolError(
                error=f"metric_filters[{idx}].op '{op}' is not supported",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={"supported_ops": sorted(ALLOWED_METRIC_FILTER_OPS)},
            )
        entry: dict[str, Any] = {"metric": metric_name.strip(), "op": norm_op}
        if norm_op == "BETWEEN":
            vals = mflt.get("values")
            if not isinstance(vals, list) or len(vals) != 2:
                return None, ToolError(
                    error=f"metric_filters[{idx}].values must have exactly 2 items for BETWEEN",
                    error_code=ErrorCode.VALIDATION_ERROR,
                )
            entry["values"] = vals
        elif "value" in mflt and mflt["value"] is not None:
            entry["value"] = mflt["value"]
        else:
            return None, ToolError(
                error=f"metric_filters[{idx}].value is required for '{norm_op}'",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        wire_mfilters.append(entry)
    return wire_mfilters, None


def _validate_order_by(order_by: Any) -> tuple[list[dict[str, str]] | None, ToolError | None]:
    if not isinstance(order_by, list):
        return None, ToolError(
            error="order_by must be a list of {'field', 'direction'} objects",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    wire_order: list[dict[str, str]] = []
    for idx, clause in enumerate(order_by):
        if not isinstance(clause, dict):
            return None, ToolError(
                error=f"order_by[{idx}] must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        field = clause.get("field")
        direction = clause.get("direction", "asc")
        if not isinstance(field, str) or not field.strip():
            return None, ToolError(
                error=f"order_by[{idx}].field must be a non-empty string",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        norm_dir = direction.strip().lower() if isinstance(direction, str) else ""
        if norm_dir not in ALLOWED_SORT_DIRECTIONS:
            return None, ToolError(
                error=f"order_by[{idx}].direction must be 'asc' or 'desc', got {direction!r}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        wire_order.append({"field": field.strip(), "direction": norm_dir})
    return wire_order, None


def _validate_str_list(
    values: Any,
    field: str,
    *,
    required: bool = False,
    hint: str | None = None,
) -> tuple[list[str] | None, ToolError | None]:
    if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
        return None, ToolError(
            error=f"{field} must be a list of non-empty strings",
            error_code=ErrorCode.VALIDATION_ERROR,
            hint=hint,
        )
    if required and not values:
        return None, ToolError(
            error=f"{field} must be a non-empty list of certified metric names",
            error_code=ErrorCode.VALIDATION_ERROR,
            hint=hint,
        )
    return [v.strip() for v in values], None


def _build_query_payload(
    metrics: Any,
    dimensions: Any = None,
    filters: Any = None,
    metric_filters: Any = None,
    time_grain: Any = None,
    order_by: Any = None,
    limit: Any = None,
) -> tuple[dict[str, Any] | None, ToolError | None]:
    """Validate and translate semantic query arguments into ``planner.Request`` JSON."""
    clean_metrics, err = _validate_str_list(
        metrics,
        "metrics",
        required=True,
        hint="Discover certified metrics with list_semantic_metrics(model=...)",
    )
    if err is not None or clean_metrics is None:
        return None, err
    payload: dict[str, Any] = {"metrics": clean_metrics}

    optional_validators: list[tuple[str, Any, Any]] = [
        ("dimensions", dimensions, lambda v: _validate_str_list(v, "dimensions")),
        ("filters", filters, _validate_filters),
        ("metricFilters", metric_filters, _validate_metric_filters),
        ("orderBy", order_by, _validate_order_by),
    ]
    for wire_key, raw_value, validator in optional_validators:
        if raw_value is None:
            continue
        cleaned, err = validator(raw_value)
        if err is not None:
            return None, err
        if cleaned:
            payload[wire_key] = cleaned

    if time_grain is not None:
        norm_grain = time_grain.strip().lower() if isinstance(time_grain, str) else ""
        if norm_grain not in ALLOWED_TIME_GRAINS:
            return None, ToolError(
                error=f"Unsupported time_grain '{time_grain}'",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={"supported_time_grains": sorted(ALLOWED_TIME_GRAINS)},
            )
        payload["timeGrain"] = norm_grain

    if limit is not None:
        limit_err = validate_limit(limit, maximum=MAX_QUERY_ROWS)
        if limit_err is not None:
            return None, limit_err
        payload["limit"] = limit

    return payload, None


def _serialized_size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def _fit_list_to_response_budget(
    base_data: dict[str, Any],
    list_key: str,
    items: list[Any],
    *,
    max_items: int | None = None,
    truncated_key: str = "truncated",
    count_key: str | None = None,
) -> tuple[dict[str, Any] | None, ToolError | None]:
    """Fit ``items`` into ``base_data[list_key]`` so the full serialized response stays <= ``MAX_QUERY_CHARS``.

    Mandatory provenance/metadata (such as SQL) is never truncated; if the response envelope
    with an empty list already exceeds ``MAX_QUERY_CHARS``, returns an explicit size error.
    """
    envelope = {
        "success": True,
        "data": {**base_data, list_key: [], truncated_key: True},
    }
    if count_key is not None:
        envelope["data"][count_key] = len(items)
    base_chars = _serialized_size(envelope)
    if base_chars > MAX_QUERY_CHARS:
        return None, ToolError(
            error=(
                f"Semantic Server response metadata/SQL ({base_chars} chars) exceeds the "
                f"{MAX_QUERY_CHARS}-character response budget"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
            hint="Narrow the requested metrics, dimensions, or filters so the response fits",
        )

    capped = items[:max_items] if max_items is not None else items
    truncated = max_items is not None and len(items) > max_items
    bounded: list[Any] = []
    # Track cumulative item characters against remaining budget after the empty-list envelope.
    remaining = MAX_QUERY_CHARS - base_chars
    used = 0
    for item in capped:
        encoded_len = _serialized_size(item) + (1 if bounded else 0)
        if used + encoded_len > remaining:
            truncated = True
            break
        bounded.append(item)
        used += encoded_len

    final_data = {**base_data, list_key: bounded, truncated_key: truncated}
    if count_key is not None:
        final_data[count_key] = len(bounded)
    return final_data, None


def _list_discovery_collection(model: str, resource: str) -> dict[str, Any]:
    model_err = validate_model_name(model)
    if model_err is not None:
        return model_err.model_dump()

    encoded = quote(model, safe="")
    resp, err = semantic_server_request("GET", f"/v1/models/{encoded}/{resource}")
    if err is not None or resp is None:
        assert err is not None
        return err.model_dump()

    raw_items = resp.get(resource)
    if not isinstance(raw_items, list):
        return ToolError(
            error=f"Semantic Server returned malformed '{resource}' payload (expected a list)",
            error_code=ErrorCode.SDK_ERROR,
        ).model_dump()

    base_data: dict[str, Any] = {
        "model": resp.get("model") or model,
        "total": len(raw_items),
    }
    data, size_err = _fit_list_to_response_budget(base_data, resource, raw_items)
    if size_err is not None or data is None:
        assert size_err is not None
        return size_err.model_dump()
    return ToolResponse(data=data).model_dump()


def list_semantic_metrics(model: str) -> dict[str, Any]:
    """List certified metrics for a published semantic model via the Semantic Server.

    Args:
        model: Published semantic model name (``ossie.name`` from ``list_semantic_models()``).

    Returns:
        dict: Response containing ``model``, bounded ``metrics`` (names, descriptions,
        synonyms, usage instructions, example questions), ``total``, and ``truncated``.
    """
    return _list_discovery_collection(model, "metrics")


def list_semantic_dimensions(model: str) -> dict[str, Any]:
    """List declared group-by dimensions for a published semantic model.

    Args:
        model: Published semantic model name.

    Returns:
        dict: Response containing ``model``, bounded ``dimensions`` (``dataset.field``,
        types, time-dimension flags, synonyms, usage instructions), ``total``, and ``truncated``.
    """
    return _list_discovery_collection(model, "dimensions")


def preview_semantic_sql(
    model: str,
    metrics: list[str],
    dimensions: list[str] | None = None,
    filters: list[dict[str, Any]] | None = None,
    metric_filters: list[dict[str, Any]] | None = None,
    time_grain: str | None = None,
    order_by: list[dict[str, Any]] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Dry-run compile a semantic query into deterministic governed SQL without executing it.

    Calls ``POST /v1/models/{model}/sql`` on the Semantic Server so agents and users can
    inspect the exact compiled SQL, governance filters, and request hash before querying
    the warehouse.

    Args:
        model: Published semantic model name.
        metrics: One or more certified metric names from ``list_semantic_metrics()``.
        dimensions: Optional group-by dimensions (``dataset.field``) from
            ``list_semantic_dimensions()``.
        filters: Optional pre-aggregation row filters (``{"field", "op", "value"|"values"}``).
        metric_filters: Optional post-aggregation filters on requested metrics.
        time_grain: Optional time grain: ``day``, ``week``, ``month``, ``quarter``, or ``year``.
        order_by: Optional sort clauses (``[{"field": "...", "direction": "asc"|"desc"}]``).
        limit: Optional row limit (1 to 200).

    Returns:
        dict: Response containing ``sql``, ``model``, ``model_version``, ``request_hash``,
        ``role``, and ``cached_plan``.
    """
    model_err = validate_model_name(model)
    if model_err is not None:
        return model_err.model_dump()

    payload, payload_err = _build_query_payload(
        metrics=metrics,
        dimensions=dimensions,
        filters=filters,
        metric_filters=metric_filters,
        time_grain=time_grain,
        order_by=order_by,
        limit=limit,
    )
    if payload_err is not None or payload is None:
        assert payload_err is not None
        return payload_err.model_dump()

    encoded = quote(model, safe="")
    resp, err = semantic_server_request("POST", f"/v1/models/{encoded}/sql", body=payload)
    if err is not None or resp is None:
        assert err is not None
        return err.model_dump()

    plan = resp.get("plan")
    if (
        not isinstance(plan, dict)
        or not isinstance(plan.get("sql"), str)
        or not plan["sql"].strip()
    ):
        return ToolError(
            error="Semantic Server returned malformed SQL plan payload (missing 'plan.sql')",
            error_code=ErrorCode.SDK_ERROR,
        ).model_dump()

    response = ToolResponse(
        data={
            "model": plan.get("model") or model,
            "model_version": plan.get("modelVersion"),
            "sql": plan["sql"],
            "request_hash": plan.get("requestHash"),
            "role": plan.get("role"),
            "authorization_fingerprint": plan.get("authorizationFingerprint"),
            "cached_plan": bool(resp.get("cachedPlan", False)),
        }
    ).model_dump()
    if _serialized_size(response) > MAX_QUERY_CHARS:
        return ToolError(
            error=(f"Compiled SQL preview exceeds the {MAX_QUERY_CHARS}-character response budget"),
            error_code=ErrorCode.VALIDATION_ERROR,
            hint="Simplify the query (fewer metrics, dimensions, or filters) and retry",
        ).model_dump()
    return response


def query_semantic_metric(
    model: str,
    metrics: list[str],
    dimensions: list[str] | None = None,
    filters: list[dict[str, Any]] | None = None,
    metric_filters: list[dict[str, Any]] | None = None,
    time_grain: str | None = None,
    order_by: list[dict[str, Any]] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Execute a governed metric query on the Semantic Server and return bounded rows.

    The Semantic Server compiles the request into deterministic, governed SQL and runs it
    on the configured query engine (Trino or StarRocks). Never write SQL yourself; pass
    certified metric and dimension names.

    Args:
        model: Published semantic model name.
        metrics: One or more certified metric names from ``list_semantic_metrics()``.
        dimensions: Optional group-by dimensions (``dataset.field``).
        filters: Optional pre-aggregation row filters (``{"field", "op", "value"|"values"}``).
        metric_filters: Optional post-aggregation filters on requested metrics.
        time_grain: Optional time grain: ``day``, ``week``, ``month``, ``quarter``, or ``year``.
        order_by: Optional sort clauses (``[{"field": "...", "direction": "asc"|"desc"}]``).
        limit: Maximum rows to request and return (1 to 200). Defaults to 50.

    Returns:
        dict: Response containing ``columns``, ``rows``, ``row_count``, ``rows_truncated``,
        ``sql`` (provenance), ``model``, ``model_version``, ``request_hash``, and timing.
    """
    model_err = validate_model_name(model)
    if model_err is not None:
        return model_err.model_dump()

    payload, payload_err = _build_query_payload(
        metrics=metrics,
        dimensions=dimensions,
        filters=filters,
        metric_filters=metric_filters,
        time_grain=time_grain,
        order_by=order_by,
        limit=limit,
    )
    if payload_err is not None or payload is None:
        assert payload_err is not None
        return payload_err.model_dump()

    encoded = quote(model, safe="")
    resp, err = semantic_server_request("POST", f"/v1/models/{encoded}/query", body=payload)
    if err is not None or resp is None:
        assert err is not None
        return err.model_dump()

    raw_rows = resp.get("rows")
    columns = resp.get("columns")
    sql = resp.get("sql")
    if (
        not isinstance(raw_rows, list)
        or not isinstance(columns, list)
        or not isinstance(sql, str)
        or not sql.strip()
    ):
        return ToolError(
            error=(
                "Semantic Server returned malformed query result payload "
                "(expected 'columns' list, 'rows' list, and non-empty 'sql')"
            ),
            error_code=ErrorCode.SDK_ERROR,
        ).model_dump()

    base_data: dict[str, Any] = {
        "model": resp.get("model") or model,
        "model_version": resp.get("modelVersion"),
        "columns": columns,
        "total_rows_returned": resp.get("rowCount", len(raw_rows)),
        "sql": sql,
        "request_hash": resp.get("requestHash"),
        "role": resp.get("role"),
        "authorization_fingerprint": resp.get("authorizationFingerprint"),
        "cached_plan": bool(resp.get("cachedPlan", False)),
        "cached_result": bool(resp.get("cachedResult", False)),
        "elapsed_ms": resp.get("elapsedMs"),
    }
    data, size_err = _fit_list_to_response_budget(
        base_data,
        "rows",
        raw_rows,
        max_items=MAX_QUERY_ROWS,
        truncated_key="rows_truncated",
        count_key="row_count",
    )
    if size_err is not None or data is None:
        assert size_err is not None
        return size_err.model_dump()
    return ToolResponse(data=data).model_dump()
