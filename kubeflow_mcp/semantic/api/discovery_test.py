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

"""Tests for list_semantic_models and get_semantic_model."""

from types import SimpleNamespace

import pytest
from kubernetes.client.exceptions import ApiException

from kubeflow_mcp.semantic.api.discovery import get_semantic_model, list_semantic_models
from kubeflow_mcp.semantic.conftest import make_semantic_model


class TestListSemanticModels:
    def test_lists_models_and_filters_by_status(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.list_namespaced_custom_object.return_value = {
            "items": [
                make_semantic_model("retail"),
                make_semantic_model("sales", drift_detected="True"),
                make_semantic_model("broken", validated="False"),
            ]
        }

        all_res = list_semantic_models()["data"]
        assert all_res["total"] == 3
        assert [m["name"] for m in all_res["models"]] == ["retail", "sales", "broken"]

        drifted = list_semantic_models(status="Drifted")["data"]
        assert drifted["total"] == 1
        assert drifted["models"][0]["name"] == "sales"

    def test_bounds_list_with_limit(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.list_namespaced_custom_object.return_value = {
            "items": [make_semantic_model(f"m-{i}") for i in range(5)]
        }

        data = list_semantic_models(limit=2)["data"]

        assert len(data["models"]) == 2
        assert data["total"] == 5
        assert data["truncated"] is True

    def test_rejects_unknown_status(self, semantic_apis: SimpleNamespace) -> None:
        res = list_semantic_models(status="unknown")

        assert res["error_code"] == "VALIDATION_ERROR"
        assert "drifted" in res["details"]["supported_statuses"]
        semantic_apis.custom.list_namespaced_custom_object.assert_not_called()

    @pytest.mark.parametrize("limit", [0, -1, 201, True])
    def test_rejects_invalid_limit(self, semantic_apis: SimpleNamespace, limit: object) -> None:
        res = list_semantic_models(limit=limit)  # type: ignore[arg-type]

        assert res["error_code"] == "VALIDATION_ERROR"
        semantic_apis.custom.list_namespaced_custom_object.assert_not_called()

    def test_maps_missing_crd_404_and_forbidden_403(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.list_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        res_404 = list_semantic_models()
        assert res_404["error_code"] == "RESOURCE_NOT_FOUND"
        assert "semanticmodels.semantic.ossie.io" in res_404["hint"]

        semantic_apis.custom.list_namespaced_custom_object.side_effect = ApiException(
            status=403, reason="Forbidden"
        )
        assert list_semantic_models()["error_code"] == "PERMISSION_DENIED"


class TestGetSemanticModel:
    def test_returns_ready_model_with_query_next_steps(
        self, semantic_apis: SimpleNamespace
    ) -> None:
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", ossie_name="retail_v1"
        )

        data = get_semantic_model("retail")["data"]

        assert data["name"] == "retail"
        assert data["health"] == "ready"
        assert any("list_semantic_metrics(model='retail_v1')" in s for s in data["next_steps"])

    def test_returns_drift_and_invalid_next_steps(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "sales", namespace="team-b", drift_detected="True"
        )
        drifted = get_semantic_model("sales", namespace="team-b")["data"]
        assert any(
            "check_semantic_drift(name='sales', namespace='team-b')" in s
            for s in drifted["next_steps"]
        )
        assert any(
            "get_semantic_model_events(name='sales', namespace='team-b')" in s
            for s in drifted["next_steps"]
        )

        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "broken", namespace="team-b", validated="False"
        )
        invalid = get_semantic_model("broken", namespace="team-b")["data"]
        assert any(
            "get_semantic_model_events(name='broken', namespace='team-b')" in s
            for s in invalid["next_steps"]
        )
        assert any(
            "update_semantic_model(name='broken', namespace='team-b'" in s
            for s in invalid["next_steps"]
        )
        assert not any("confirmed=True" in s for s in invalid["next_steps"])

    def test_rejects_invalid_k8s_name(self, semantic_apis: SimpleNamespace) -> None:
        res = get_semantic_model("../bad")

        assert res["error_code"] == "VALIDATION_ERROR"
        semantic_apis.custom.get_namespaced_custom_object.assert_not_called()

    def test_missing_model_is_not_found(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )

        assert get_semantic_model("missing")["error_code"] == "RESOURCE_NOT_FOUND"
