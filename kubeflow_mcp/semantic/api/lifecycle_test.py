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
    def test_preview_does_not_replace(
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
        assert res["config"]["removed_views"] == ["v_revenue_monthly"]
        semantic_apis.custom.replace_namespaced_custom_object.assert_not_called()

    def test_confirmed_replaces_supplied_blocks_and_removes_omitted_keys(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "ml-engineer"
        )
        stored = make_semantic_model("retail", managed=True, resource_version="99")
        semantic_apis.custom.get_namespaced_custom_object.return_value = stored

        def fake_replace(**kwargs: object) -> dict[str, object]:
            nonlocal stored
            stored = kwargs["body"]  # type: ignore[assignment]
            return stored

        semantic_apis.custom.replace_namespaced_custom_object.side_effect = fake_replace

        # Replace connection (preserving viewDatabase so views stay intact), ossie (omitting
        # metrics), and governance (with required roles list, omitting defaultRole/external).
        res = update_semantic_model(
            name="retail",
            connection={
                "catalog": "trino",
                "database": "sales_db",
                "viewDatabase": "semantic_views",
            },
            ossie={"name": "retail", "datasets": [{"name": "orders", "source": "orders"}]},
            governance={"roles": []},
            confirmed=True,
        )

        assert res["success"] is True
        assert res["data"]["updated"] is True
        # Single GET authorizes and supplies resourceVersion (no second-GET TOCTOU window).
        assert semantic_apis.custom.get_namespaced_custom_object.call_count == 1
        assert stored["metadata"]["resourceVersion"] == "99"
        # Omitted nested fields were removed rather than merge-retained.
        assert "metrics" not in stored["spec"]["ossie"]
        assert stored["spec"]["governance"] == {"roles": []}
        assert "defaultRole" not in stored["spec"]["governance"]
        assert "external" not in stored["spec"]["governance"]
        # Untouched top-level spec blocks are preserved.
        assert stored["spec"]["views"] == [
            {
                "name": "v_revenue_monthly",
                "metrics": ["total_revenue"],
                "dimensions": ["orders.order_date"],
                "timeGrain": "month",
                "role": "analyst",
            }
        ]

    def test_rejects_empty_governance_and_view_database_shift_with_active_views(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "ml-engineer"
        )
        # Empty governance object lacks CRD-required 'roles'.
        assert (
            create_semantic_model(
                name="retail",
                connection=sample_connection(),
                ossie=sample_ossie(),
                governance={},
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            update_semantic_model(name="retail", governance={})["error_code"] == "VALIDATION_ERROR"
        )

        # Changing viewDatabase (explicit -> omitted, omitted -> explicit, or explicit A -> B)
        # while views are declared is rejected conservatively without assuming operator defaults.
        stored = make_semantic_model("retail", managed=True)
        stored["spec"]["connection"]["viewDatabase"] = "custom_views"
        semantic_apis.custom.get_namespaced_custom_object.return_value = stored
        shifted = update_semantic_model(
            name="retail",
            connection={"catalog": "iceberg", "database": "retail_db"},
            confirmed=True,
        )
        assert shifted["error_code"] == "VALIDATION_ERROR"
        assert "viewDatabase" in shifted["error"]
        semantic_apis.custom.replace_namespaced_custom_object.assert_not_called()

        # Omitted -> explicit "semantic_views" is also rejected because operator default may differ.
        stored_omitted = make_semantic_model("retail", managed=True)
        stored_omitted["spec"]["connection"].pop("viewDatabase", None)
        semantic_apis.custom.get_namespaced_custom_object.return_value = stored_omitted
        omitted_to_explicit = update_semantic_model(
            name="retail",
            connection={
                "catalog": "iceberg",
                "database": "retail_db",
                "viewDatabase": "semantic_views",
            },
            confirmed=True,
        )
        assert omitted_to_explicit["error_code"] == "VALIDATION_ERROR"
        assert "operator default" in omitted_to_explicit["error"]
        semantic_apis.custom.replace_namespaced_custom_object.assert_not_called()

        # Omitted -> omitted preserves the operator default and succeeds.
        semantic_apis.custom.replace_namespaced_custom_object.return_value = stored_omitted
        omitted_preserved = update_semantic_model(
            name="retail",
            connection={"catalog": "trino", "database": "retail_db"},
            confirmed=True,
        )
        assert omitted_preserved["success"] is True

        # Clearing views at the same time permits changing viewDatabase cleanly.
        semantic_apis.custom.get_namespaced_custom_object.return_value = stored
        semantic_apis.custom.replace_namespaced_custom_object.return_value = stored
        migrated = update_semantic_model(
            name="retail",
            connection={"catalog": "iceberg", "database": "retail_db"},
            views=[],
            confirmed=True,
        )
        assert migrated["success"] is True

    def test_maps_k8s_client_construction_errors_to_tool_error(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api.lifecycle.get_custom_objects_api",
            lambda: (_ for _ in ()).throw(RuntimeError("kubeconfig unreadable")),
        )

        upd = update_semantic_model(name="retail", connection=sample_connection())
        assert upd["success"] is False
        assert upd["error_code"] == "KUBERNETES_ERROR"

        dele = delete_semantic_model(name="retail")
        assert dele["success"] is False
        assert dele["error_code"] == "KUBERNETES_ERROR"

    def test_blocks_non_admin_on_unmanaged_model_and_concurrent_conflict(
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
        semantic_apis.custom.replace_namespaced_custom_object.assert_not_called()

        # Concurrent relabeling after GET triggers a 409 resourceVersion conflict on replace.
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True, resource_version="10"
        )
        semantic_apis.custom.replace_namespaced_custom_object.side_effect = ApiException(
            status=409, reason="Conflict"
        )
        conflict = update_semantic_model(
            name="retail", connection=sample_connection(), confirmed=True
        )
        assert conflict["error_code"] == "VALIDATION_ERROR"

    def test_platform_admin_can_update_unmanaged_model(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "platform-admin"
        )
        cr = make_semantic_model("retail", managed=False)
        semantic_apis.custom.get_namespaced_custom_object.return_value = cr
        semantic_apis.custom.replace_namespaced_custom_object.return_value = cr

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

    def test_confirmed_deletes_with_uid_and_resource_version_preconditions(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "data-scientist"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True, uid="uid-abc", resource_version="77"
        )

        res = delete_semantic_model(name="retail", confirmed=True)

        assert res["success"] is True
        assert res["data"] == {"deleted": True, "name": "retail", "namespace": "analytics"}
        call = semantic_apis.custom.delete_namespaced_custom_object.call_args.kwargs
        assert call["body"] == {
            "apiVersion": "v1",
            "kind": "DeleteOptions",
            "preconditions": {"uid": "uid-abc", "resourceVersion": "77"},
        }

    def test_delete_rejects_replacement_or_relabeling_conflict(
        self, semantic_apis: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "kubeflow_mcp.semantic.api._common.get_effective_persona", lambda: "data-scientist"
        )
        semantic_apis.custom.get_namespaced_custom_object.return_value = make_semantic_model(
            "retail", managed=True, uid="uid-orig", resource_version="12"
        )
        semantic_apis.custom.delete_namespaced_custom_object.side_effect = ApiException(
            status=409, reason="Conflict: precondition failed"
        )

        res = delete_semantic_model(name="retail", confirmed=True)

        assert res["error_code"] == "VALIDATION_ERROR"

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
