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

"""Tests for the Semantic Operator CR serialization helpers."""

import json

from kubeflow_mcp.semantic.conftest import make_event, make_semantic_model
from kubeflow_mcp.semantic.types import (
    MAX_ITEMS_PER_SECTION,
    classify_model_health,
    drift_report_for_model,
    event_to_dict,
    semantic_model_summary,
    semantic_model_to_dict,
)


def test_classify_model_health_states() -> None:
    assert classify_model_health(True, True, True, False, True, has_views=True) == "ready"
    assert classify_model_health(True, True, True, False, None, has_views=False) == "ready"
    assert classify_model_health(True, True, True, False, None, has_views=True) == "pending"
    assert (
        classify_model_health(True, True, True, False, True, has_views=True, reconciled=False)
        == "pending"
    )
    assert classify_model_health(True, True, True, True, True) == "drifted"
    assert classify_model_health(False, None, None, None, None) == "invalid"
    assert classify_model_health(True, False, None, None, None) == "invalid"
    assert classify_model_health(True, True, True, False, False) == "invalid"
    assert classify_model_health(None, None, None, None, None) == "pending"


def test_stale_generation_and_unconfirmed_views_never_report_ready() -> None:
    # Spec bumped to generation 2 while status still reflects generation 1.
    stale_cr = make_semantic_model("retail", generation=2, observed_generation=1)
    details = semantic_model_to_dict(stale_cr)
    drift = drift_report_for_model(stale_cr)

    assert details["generation"] == 2
    assert details["observed_generation"] == 1
    assert details["reconciled"] is False
    assert details["health"] == "pending"
    assert drift["generation"] == 2
    assert drift["observed_generation"] == 1
    assert drift["reconciled"] is False
    assert drift["health"] == "pending"

    # Condition-level observedGeneration mismatch is also treated as not yet reconciled.
    cond_stale = make_semantic_model("retail", generation=2, observed_generation=2)
    for cond in cond_stale["status"]["conditions"]:
        if cond["type"] == "Published":
            cond["observedGeneration"] = 1
    assert semantic_model_summary(cond_stale)["reconciled"] is False
    assert semantic_model_summary(cond_stale)["health"] == "pending"

    # Model declaring views without a ViewsReady condition is pending until confirmed.
    unconfirmed_views = make_semantic_model("retail", views_ready=None)
    assert semantic_model_summary(unconfirmed_views)["health"] == "pending"

    # Model with no declared views does not require ViewsReady to be ready.
    no_views = make_semantic_model("retail", views=[], views_ready=None)
    assert semantic_model_summary(no_views)["health"] == "ready"


def test_semantic_model_summary_and_details_are_json_safe() -> None:
    cr = make_semantic_model()

    summary = semantic_model_summary(cr)
    details = semantic_model_to_dict(cr)

    json.dumps(summary)
    json.dumps(details)
    assert summary["name"] == "retail"
    assert summary["namespace"] == "analytics"
    assert summary["catalog"] == "iceberg"
    assert summary["database"] == "retail_db"
    assert summary["managed_by_mcp"] is True
    assert summary["dataset_count"] == 1
    assert summary["metric_count"] == 1
    assert summary["view_count"] == 1
    assert summary["role_count"] == 1
    assert summary["generation"] == 1
    assert summary["observed_generation"] == 1
    assert summary["reconciled"] is True
    assert summary["health"] == "ready"

    assert details["datasets"][0]["dimensions"] == ["order_date", "region"]
    assert details["governance"]["default_role"] == "analyst"
    assert details["governance"]["external_provider"] == "opa-prod"
    assert details["governance"]["roles"][0]["deny_fields_count"] == 1
    assert details["governance"]["roles"][0]["row_filters_count"] == 1
    assert details["views"][0]["time_grain"] == "month"
    assert details["truncated"] is False


def test_semantic_model_details_bound_large_sections() -> None:
    cr = make_semantic_model()
    cr["spec"]["ossie"]["metrics"] = [
        {"name": f"m_{i}", "description": f"Metric {i}"} for i in range(MAX_ITEMS_PER_SECTION + 5)
    ]

    details = semantic_model_to_dict(cr)

    assert len(details["metrics"]) == MAX_ITEMS_PER_SECTION
    assert details["truncated"] is True


def test_semantic_model_details_mark_truncated_dimensions() -> None:
    cr = make_semantic_model()
    cr["spec"]["ossie"]["datasets"][0]["fields"] = [
        {
            "name": f"dim_{i}",
            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": f"c_{i}"}]},
            "dimension": {"is_time": False},
        }
        for i in range(MAX_ITEMS_PER_SECTION + 1)
    ]

    details = semantic_model_to_dict(cr)

    assert len(details["datasets"][0]["dimensions"]) == MAX_ITEMS_PER_SECTION
    assert details["truncated"] is True


def test_event_to_dict_prefers_series_last_observed_time_and_count() -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace

    first = datetime(2026, 11, 15, 10, 0, tzinfo=timezone.utc)
    latest = datetime(2026, 11, 15, 10, 20, tzinfo=timezone.utc)
    ev = SimpleNamespace(
        type="Warning",
        reason="SchemaDrift",
        message="Repeated drift",
        count=None,
        first_timestamp=None,
        last_timestamp=None,
        event_time=first,
        series=SimpleNamespace(count=4, last_observed_time=latest),
        source=SimpleNamespace(component="semantic-operator"),
    )

    data = event_to_dict(ev)

    assert data["count"] == 4
    assert data["first_timestamp"] == first.isoformat()
    assert data["last_timestamp"] == latest.isoformat()


def test_drift_report_surfaces_drifted_bindings_and_failing_conditions() -> None:
    cr = make_semantic_model("sales", drift_detected="True", views_ready="False")

    report = drift_report_for_model(cr)

    assert report["health"] == "drifted"
    assert len(report["drifted_bindings"]) == 1
    assert report["drifted_bindings"][0]["dataset"] == "orders"
    assert "DriftDetected" in report["failing_conditions"]
    assert "ViewsReady" in report["failing_conditions"]


def test_missing_fields_do_not_raise() -> None:
    data = semantic_model_to_dict({})
    assert data["name"] is None
    assert data["health"] == "pending"
    assert data["datasets"] == []
    assert data["governance"] is None


def test_event_to_dict_is_json_safe() -> None:
    data = event_to_dict(make_event(reason="SchemaDrift", event_type="Warning"))
    json.dumps(data)
    assert data["reason"] == "SchemaDrift"
    assert data["type"] == "Warning"
    assert data["source"] == "semantic-operator"
