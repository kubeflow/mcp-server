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

"""Tests for check_semantic_drift and get_semantic_model_events."""

from datetime import datetime, timezone
from types import SimpleNamespace

from kubernetes.client.exceptions import ApiException

from kubeflow_mcp.semantic.api.monitoring import (
    check_semantic_drift,
    get_semantic_model_events,
)
from kubeflow_mcp.semantic.conftest import make_event, make_semantic_model


class TestCheckSemanticDrift:
    def test_checks_single_drifted_model(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "sales", namespace="team-b", drift_detected="True"
        )

        data = check_semantic_drift("sales", namespace="team-b")["data"]

        assert data["total_models"] == 1
        assert data["drifted_count"] == 1
        assert data["healthy_count"] == 0
        assert data["models"][0]["drifted_bindings"][0]["dataset"] == "orders"
        assert any(
            "get_semantic_model_events(name='sales', namespace='team-b')" in s
            for s in data["next_steps"]
        )
        assert any(
            "update_semantic_model(name='sales', namespace='team-b'" in s
            for s in data["next_steps"]
        )
        assert not any("confirmed=True" in s for s in data["next_steps"])

    def test_checks_all_models_in_namespace(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.list_namespaced_custom_object.return_value = {
            "items": [
                make_semantic_model("retail"),
                make_semantic_model("sales", drift_detected="True"),
                make_semantic_model("broken", validated="False"),
            ]
        }

        data = check_semantic_drift()["data"]

        assert data["total_models"] == 3
        assert data["healthy_count"] == 1
        assert data["drifted_count"] == 1
        assert data["invalid_count"] == 1
        assert data["truncated"] is False

    def test_rejects_invalid_model_name(self, semantic_apis: SimpleNamespace) -> None:
        res = check_semantic_drift("BAD_NAME")

        assert res["error_code"] == "VALIDATION_ERROR"
        semantic_apis.custom.get_namespaced_custom_object.assert_not_called()

    def test_maps_not_found_on_single_model(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )

        assert check_semantic_drift("missing")["error_code"] == "RESOURCE_NOT_FOUND"


class TestGetSemanticModelEvents:
    def test_returns_events_sorted_newest_first(self, semantic_apis: SimpleNamespace) -> None:
        older = make_event(
            reason="Validated",
            ts=datetime(2026, 11, 15, 10, 0, tzinfo=timezone.utc),
        )
        newer = make_event(
            reason="SchemaDrift",
            event_type="Warning",
            ts=datetime(2026, 11, 15, 10, 10, tzinfo=timezone.utc),
        )
        semantic_apis.core.list_namespaced_event.return_value = SimpleNamespace(
            items=[older, newer]
        )

        data = get_semantic_model_events("sales", limit=10)["data"]

        assert [e["reason"] for e in data["events"]] == ["SchemaDrift", "Validated"]
        assert data["total"] == 2
        assert data["truncated"] is False
        call = semantic_apis.core.list_namespaced_event.call_args.kwargs
        assert call["namespace"] == "analytics"
        assert (
            call["field_selector"] == "involvedObject.name=sales,involvedObject.kind=SemanticModel"
        )

    def test_bounds_events_by_limit(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.core.list_namespaced_event.return_value = SimpleNamespace(
            items=[make_event(reason=f"Ev{i}") for i in range(5)]
        )

        data = get_semantic_model_events("sales", limit=2)["data"]

        assert len(data["events"]) == 2
        assert data["truncated"] is True

    def test_rejects_invalid_name_and_limit(self, semantic_apis: SimpleNamespace) -> None:
        assert get_semantic_model_events("../bad")["error_code"] == "VALIDATION_ERROR"
        assert get_semantic_model_events("sales", limit=0)["error_code"] == "VALIDATION_ERROR"
        semantic_apis.core.list_namespaced_event.assert_not_called()

    def test_maps_forbidden(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.core.list_namespaced_event.side_effect = ApiException(
            status=403, reason="Forbidden"
        )

        assert get_semantic_model_events("sales")["error_code"] == "PERMISSION_DENIED"
