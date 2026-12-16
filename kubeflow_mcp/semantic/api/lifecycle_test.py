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

"""Tests for create_semantic_model, update_semantic_model, and delete_semantic_model."""

from types import SimpleNamespace

import pytest
from kubernetes.client.exceptions import ApiException

from kubeflow_mcp.common.utils import MCP_MANAGED_LABEL, MCP_MANAGED_VALUE
from kubeflow_mcp.semantic.api.lifecycle import (
    create_semantic_model,
    delete_semantic_model,
    update_semantic_model,
)
from kubeflow_mcp.semantic.conftest import (
    make_semantic_model,
    sample_connection,
    sample_ossie,
)


class TestCreateSemanticModel:
    def test_preview_does_not_write(self, semantic_apis: SimpleNamespace) -> None:
        res = create_semantic_model(
            name="retail",
            connection=sample_connection(),
            ossie=sample_ossie(),
        )

        assert res["status"] == "preview"
        assert res["config"]["action"] == "create_semantic_model"
        assert res["config"]["dataset_names"] == ["orders"]
        assert res["config"]["labels"] == {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}
        semantic_apis.custom.create_namespaced_custom_object.assert_not_called()

    def test_confirmed_creates_cr_with_mcp_ownership_label(
        self, semantic_apis: SimpleNamespace
    ) -> None:
        semantic_apis.custom.create_namespaced_custom_object.return_value = make_semantic_model(
            "retail"
        )

        res = create_semantic_model(
            name="retail",
            connection=sample_connection(),
            ossie=sample_ossie(),
            governance={"defaultRole": "analyst", "roles": [{"name": "analyst"}]},
            views=[{"name": "v_rev", "metrics": ["total_revenue"]}],
            joins=[{"relationship": "orders_to_store", "type": "LEFT"}],
            metric_constraints=[
                {"metric": "total_revenue", "allowedDimensions": ["orders.region"]}
            ],
            confirmed=True,
        )

        assert res["success"] is True
        assert res["data"]["created"] is True
        call = semantic_apis.custom.create_namespaced_custom_object.call_args.kwargs
        assert call["group"] == "semantic.ossie.io"
        assert call["version"] == "v1alpha1"
        assert call["plural"] == "semanticmodels"
        assert call["namespace"] == "analytics"
        body = call["body"]
        assert body["metadata"]["labels"] == {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}
        assert "metricConstraints" in body["spec"]
        assert "governance" in body["spec"]
        assert "governance" not in body["spec"]["ossie"]

    @pytest.mark.parametrize("bad_confirmed", ["false", "true", 1, None])
    def test_rejects_non_bool_confirmed(
        self, semantic_apis: SimpleNamespace, bad_confirmed: object
    ) -> None:
        res = create_semantic_model(
            name="retail",
            connection=sample_connection(),
            ossie=sample_ossie(),
            confirmed=bad_confirmed,  # type: ignore[arg-type]
        )

        assert res["error_code"] == "VALIDATION_ERROR"
        semantic_apis.custom.create_namespaced_custom_object.assert_not_called()

    def test_validates_connection_and_ossie_inputs(self, semantic_apis: SimpleNamespace) -> None:
        assert (
            create_semantic_model(
                name="retail",
                connection={"catalog": "iceberg"},
                ossie=sample_ossie(),
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            create_semantic_model(
                name="retail",
                connection=sample_connection(),
                ossie={"name": "retail", "datasets": []},
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            create_semantic_model(
                name="retail",
                connection=sample_connection(),
                ossie=sample_ossie(),
                views="not-a-list",  # type: ignore[arg-type]
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        semantic_apis.custom.create_namespaced_custom_object.assert_not_called()

    def test_maps_conflict_409(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.create_namespaced_custom_object.side_effect = ApiException(
            status=409, reason="Conflict"
        )

        res = create_semantic_model(
            name="retail",
            connection=sample_connection(),
            ossie=sample_ossie(),
            confirmed=True,
        )

        assert res["error_code"] == "VALIDATION_ERROR"


class TestUpdateSemanticModel:
    def test_preview_does_not_patch(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "ml-engineer"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True
        )

        res = update_semantic_model(
            name="retail",
            views=[{"name": "v_rev", "metrics": ["total_revenue"]}],
        )

        assert res["status"] == "preview"
        assert res["config"]["changed_fields"] == ["views"]
        semantic_apis.custom.patch_namespaced_custom_object.assert_not_called()

    def test_confirmed_patches_with_resource_version(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "ml-engineer"
        )
        cr = make_semantic_model("retail", managed=True, resource_version="99")
        semantic_apis.custom.get_namespaced_custom_object.return_value = cr
        semantic_apis.custom.patch_namespaced_custom_object.return_value = cr

        res = update_semantic_model(
            name="retail",
            connection=sample_connection(),
            confirmed=True,
        )

        assert res["success"] is True
        assert res["data"]["updated"] is True
        call = semantic_apis.custom.patch_namespaced_custom_object.call_args.kwargs
        assert call["body"]["metadata"] == {"resourceVersion": "99"}
        assert call["body"]["spec"] == {"connection": sample_connection()}

    def test_blocks_non_admin_on_unmanaged_model(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "ml-engineer"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=False
        )

        res = update_semantic_model(name="retail", connection=sample_connection(), confirmed=True)

        assert res["error_code"] == "VALIDATION_ERROR"
        assert "not created by kubeflow-mcp" in res["error"]
        semantic_apis.custom.patch_namespaced_custom_object.assert_not_called()

    def test_platform_admin_can_update_unmanaged_model(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "platform-admin"
        )
        cr = make_semantic_model("retail", managed=False)
        semantic_apis.custom.get_namespaced_custom_object.return_value = cr
        semantic_apis.custom.patch_namespaced_custom_object.return_value = cr

        res = update_semantic_model(name="retail", connection=sample_connection(), confirmed=True)

        assert res["success"] is True

    def test_requires_at_least_one_field_and_reports_missing_cr(
        self, semantic_apis: SimpleNamespace
    ) -> None:
        assert update_semantic_model(name="retail")["error_code"] == "VALIDATION_ERROR"

        semantic_apis.custom.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        res = update_semantic_model(name="missing", connection=sample_connection())
        assert res["error_code"] == "RESOURCE_NOT_FOUND"


class TestDeleteSemanticModel:
    def test_preview_does_not_delete(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "data-scientist"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True
        )

        res = delete_semantic_model(name="retail")

        assert res["status"] == "preview"
        assert res["config"]["destructive"] is True
        semantic_apis.custom.delete_namespaced_custom_object.assert_not_called()

    def test_confirmed_deletes_mcp_managed_model(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "data-scientist"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True
        )

        res = delete_semantic_model(name="retail", confirmed=True)

        assert res["success"] is True
        assert res["data"] == {"deleted": True, "name": "retail", "namespace": "analytics"}
        semantic_apis.custom.delete_namespaced_custom_object.assert_called_once()

    def test_blocks_non_admin_delete_of_unmanaged_model(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "data-scientist"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=False
        )

        res = delete_semantic_model(name="retail", confirmed=True)

        assert res["error_code"] == "VALIDATION_ERROR"
        semantic_apis.custom.delete_namespaced_custom_object.assert_not_called()

    def test_missing_model_is_not_found(self, semantic_apis: SimpleNamespace) -> None:
        semantic_apis.custom.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )

        assert delete_semantic_model(name="missing")["error_code"] == "RESOURCE_NOT_FOUND"
