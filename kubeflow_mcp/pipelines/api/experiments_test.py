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

"""Tests for the experiment tools."""

import pytest

from kubeflow_mcp.pipelines.api.experiments import (
    _page_has_resources,
    create_experiment,
    delete_experiment,
    get_experiment,
    list_experiments,
)
from kubeflow_mcp.pipelines.conftest import ApiException, make_experiment, make_page

NOT_FOUND = ValueError("Experiment not found: 'churn'. Use create_experiment() to create one.")


@pytest.mark.parametrize(
    ("model_name", "field"),
    [
        ("V2beta1ListRunsResponse", "runs"),
        ("V2beta1ListRecurringRunsResponse", "recurring_runs"),
    ],
)
def test_generated_kfp_client_represents_omitted_empty_lists_as_none(model_name, field):
    from types import SimpleNamespace

    kfp_server_api = pytest.importorskip("kfp_server_api")
    response = kfp_server_api.ApiClient().deserialize(SimpleNamespace(data=b"{}"), model_name)

    assert getattr(response, field) is None
    assert _page_has_resources(response, field) is False


class TestListExperiments:
    def test_returns_experiments_and_paging(self, kfp_client):
        kfp_client.list_experiments.return_value = make_page(
            "experiments", [make_experiment()], token="next", total=3
        )

        result = list_experiments(limit=1)

        assert result["success"] is True
        data = result["data"]
        assert data["experiments"][0]["name"] == "churn"
        assert data["experiments"][0]["storage_state"] == "available"
        assert data["experiments"][0]["created_at"].startswith("2026-10-20")
        assert data["has_more"] is True and data["next_page_token"] == "next"
        assert data["total"] == 3
        kfp_client.list_experiments.assert_called_once_with(page_token="", page_size=1)

    def test_experiments_from_other_namespaces_are_dropped(self, kfp_client):
        kfp_client.list_experiments.return_value = make_page(
            "experiments",
            [make_experiment(), make_experiment("other", "e-2", namespace="team-b")],
        )

        data = list_experiments()["data"]

        assert [e["name"] for e in data["experiments"]] == ["churn"]
        assert data["experiments_filtered"] == 1

    @pytest.mark.parametrize("limit", [0, 201, True])
    def test_rejects_limit_out_of_range(self, kfp_client, limit):
        assert list_experiments(limit=limit)["error_code"] == "VALIDATION_ERROR"
        kfp_client.list_experiments.assert_not_called()

    def test_permission_denied_maps_to_error_code(self, kfp_client):
        kfp_client.list_experiments.side_effect = ApiException(403, "Forbidden")
        assert list_experiments()["error_code"] == "PERMISSION_DENIED"


class TestGetExperiment:
    def test_returns_experiment_with_next_steps(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment()

        data = get_experiment("churn")["data"]

        assert data["experiment_id"] == "e-1"
        assert any("list_pipeline_runs(experiment='churn')" in s for s in data["next_steps"])

    def test_missing_is_not_found(self, kfp_client):
        kfp_client.get_experiment.side_effect = NOT_FOUND
        assert get_experiment("churn")["error_code"] == "RESOURCE_NOT_FOUND"

    def test_other_namespace_is_refused(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment(namespace="team-b")
        result = get_experiment("churn")
        assert result["error_code"] == "PERMISSION_DENIED"
        assert "not in namespace 'team-a'" in result["error"]

    def test_empty_namespace_is_refused_with_an_allowlist(self, kfp_client, monkeypatch):
        monkeypatch.setattr(
            "kubeflow_mcp.pipelines.api._common.get_allowed_namespaces", lambda: ["team-a"]
        )
        kfp_client.get_experiment.return_value = make_experiment(namespace="")
        assert get_experiment("churn")["error_code"] == "PERMISSION_DENIED"

    def test_empty_namespace_is_allowed_without_an_allowlist(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment(namespace="")
        assert get_experiment("churn")["success"] is True

    @pytest.mark.parametrize("name", ["", "pipeline.yaml", "bad\nname"])
    def test_rejects_bad_names_before_any_call(self, kfp_client, name):
        assert get_experiment(name)["error_code"] == "VALIDATION_ERROR"
        assert kfp_client.namespaces == []


class TestCreateExperiment:
    def test_preview_does_not_create(self, kfp_client):
        kfp_client.get_experiment.side_effect = NOT_FOUND

        result = create_experiment("churn", description="churn runs")

        assert result["status"] == "preview"
        assert result["config"] == {
            "name": "churn",
            "description": "churn runs",
            "namespace": "team-a",
        }
        kfp_client.create_experiment.assert_not_called()

    def test_confirm_creates(self, kfp_client):
        kfp_client.get_experiment.side_effect = NOT_FOUND
        kfp_client.create_experiment.return_value = make_experiment()

        result = create_experiment("churn", description="churn runs", confirmed=True)

        assert result["success"] is True
        assert result["data"]["created"] is True
        kfp_client.create_experiment.assert_called_once_with("churn", description="churn runs")

    @pytest.mark.parametrize("confirmed", [False, True])
    def test_existing_experiment_is_returned_unchanged(self, kfp_client, confirmed):
        kfp_client.get_experiment.return_value = make_experiment()

        result = create_experiment("churn", confirmed=confirmed)

        assert result["success"] is True
        assert result["data"]["created"] is False
        assert "already exists" in result["data"]["message"]
        kfp_client.create_experiment.assert_not_called()

    def test_existing_experiment_in_other_namespace_is_refused(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment(namespace="team-b")
        assert create_experiment("churn")["error_code"] == "PERMISSION_DENIED"

    def test_ambiguous_name_is_reported(self, kfp_client):
        kfp_client.get_experiment.side_effect = ValueError(
            "Multiple experiments found with name 'churn': ['e-1', 'e-2']."
        )
        assert create_experiment("churn")["error_code"] == "VALIDATION_ERROR"

    @pytest.mark.parametrize("confirmed", ["true", 1, None])
    def test_rejects_non_bool_confirmed(self, kfp_client, confirmed):
        result = create_experiment("churn", confirmed=confirmed)
        assert result["error_code"] == "VALIDATION_ERROR"
        kfp_client.create_experiment.assert_not_called()

    def test_rejects_long_description(self, kfp_client):
        result = create_experiment("churn", description="x" * 1001)
        assert result["error_code"] == "VALIDATION_ERROR"
        assert kfp_client.namespaces == []

    def test_create_failure_is_mapped(self, kfp_client):
        kfp_client.get_experiment.side_effect = NOT_FOUND
        kfp_client.create_experiment.side_effect = ApiException(403, "Forbidden")
        result = create_experiment("churn", confirmed=True)
        assert result["error_code"] == "PERMISSION_DENIED"


class TestDeleteExperiment:
    @pytest.fixture(autouse=True)
    def _default_experiment(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment()

    def test_preview_does_not_delete_and_says_runs_are_kept(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment()

        result = delete_experiment("churn")

        assert result["status"] == "preview"
        assert "does not cascade-delete runs" in result["message"]
        assert result["config"]["experiment"]["experiment_id"] == "e-1"
        kfp_client.delete_experiment.assert_not_called()

    def test_preview_checks_runs_and_recurring_runs_with_bounded_requests(self, kfp_client):
        from kubeflow_mcp.common.utils import K8S_TIMEOUT

        result = delete_experiment("churn")

        assert result["status"] == "preview"
        kfp_client._backend.run_api.run_service_list_runs.assert_called_once_with(
            namespace="team-a",
            experiment_id="e-1",
            page_token="",
            page_size=1,
            _request_timeout=K8S_TIMEOUT,
        )
        recurring_call = kfp_client._backend.run_api.api_client.call_api.call_args
        assert recurring_call.args[:2] == ("/apis/v2beta1/recurringruns", "GET")
        assert dict(recurring_call.args[3]) == {
            "page_token": "",
            "page_size": 1,
            "namespace": "team-a",
            "experiment_id": "e-1",
        }
        assert recurring_call.kwargs["_request_timeout"] == K8S_TIMEOUT
        assert recurring_call.kwargs["auth_settings"] == ["Bearer"]
        kfp_client.delete_experiment.assert_not_called()

    def test_omitted_empty_lists_allow_experiment_deletion(self, kfp_client):
        kfp_client._backend.run_api.run_service_list_runs.return_value = make_page(
            "runs", None, total=0
        )
        kfp_client._backend.run_api.api_client.call_api.return_value = make_page(
            "recurring_runs", None, total=0
        )

        preview = delete_experiment("churn")
        confirmed = delete_experiment("churn", confirmed=True)

        assert preview["status"] == "preview"
        assert confirmed["data"]["deleted"] is True
        kfp_client.delete_experiment.assert_called_once_with("churn")

    @pytest.mark.parametrize("confirmed", [False, True])
    @pytest.mark.parametrize("dependency", ["runs", "recurring_runs"])
    def test_refuses_deletion_when_dependencies_exist(self, kfp_client, confirmed, dependency):
        if dependency == "runs":
            kfp_client._backend.run_api.run_service_list_runs.return_value = make_page(
                "runs", [object()], total=1
            )
            kfp_client._backend.run_api.api_client.call_api.return_value = make_page(
                "recurring_runs", None, total=0
            )
            expected_detail = "pipeline runs"
        else:
            kfp_client._backend.run_api.run_service_list_runs.return_value = make_page(
                "runs", None, total=0
            )
            kfp_client._backend.run_api.api_client.call_api.return_value = make_page(
                "recurring_runs", [object()], total=1
            )
            expected_detail = "recurring runs"

        result = delete_experiment("churn", confirmed=confirmed)

        assert result["error_code"] == "VALIDATION_ERROR"
        assert expected_detail in result["error"]
        assert result["details"]["retained_resources"] == [expected_detail]
        kfp_client.delete_experiment.assert_not_called()

    @pytest.mark.parametrize("dependency", ["runs", "recurring_runs"])
    def test_refuses_deletion_when_dependency_page_has_more(self, kfp_client, dependency):
        if dependency == "runs":
            kfp_client._backend.run_api.run_service_list_runs.return_value = make_page(
                "runs", [], token="next-page", total=1
            )
        else:
            kfp_client._backend.run_api.api_client.call_api.return_value = make_page(
                "recurring_runs", [], token="next-page", total=1
            )

        result = delete_experiment("churn", confirmed=True)

        assert result["error_code"] == "VALIDATION_ERROR"
        assert result["details"]["retained_resources"]
        kfp_client.delete_experiment.assert_not_called()

    @pytest.mark.parametrize("dependency", ["runs", "recurring_runs"])
    def test_dependency_lookup_failure_does_not_delete(self, kfp_client, dependency):
        if dependency == "runs":
            kfp_client._backend.run_api.run_service_list_runs.side_effect = ApiException(
                500, "Internal Server Error"
            )
        else:
            kfp_client._backend.run_api.api_client.call_api.side_effect = ApiException(
                500, "Internal Server Error"
            )

        result = delete_experiment("churn", confirmed=True)

        assert result["error_code"] == "SDK_ERROR"
        assert "check dependencies" in result["error"]
        kfp_client.delete_experiment.assert_not_called()

    def test_confirm_rechecks_dependencies_after_preview(self, kfp_client):
        from kubeflow_mcp.common.utils import K8S_TIMEOUT

        kfp_client._backend.run_api.run_service_list_runs.side_effect = [
            make_page("runs", [], total=0),
            make_page("runs", [object()], total=1),
        ]

        preview = delete_experiment("churn")
        confirmed = delete_experiment("churn", confirmed=True)

        assert preview["status"] == "preview"
        assert confirmed["error_code"] == "VALIDATION_ERROR"
        kfp_client._backend.run_api.run_service_list_runs.assert_called_with(
            namespace="team-a",
            experiment_id="e-1",
            page_token="",
            page_size=1,
            _request_timeout=K8S_TIMEOUT,
        )
        kfp_client.delete_experiment.assert_not_called()

    @pytest.mark.parametrize("dependency", ["runs", "recurring_runs"])
    @pytest.mark.parametrize("malformed_resources", [{}, "", False, 0, ()])
    def test_malformed_dependency_response_fails_closed(
        self, kfp_client, dependency, malformed_resources
    ):
        malformed_page = make_page(
            "runs" if dependency == "runs" else "recurring_runs",
            malformed_resources,
            total=0,
        )
        if dependency == "runs":
            kfp_client._backend.run_api.run_service_list_runs.return_value = malformed_page
        else:
            kfp_client._backend.run_api.api_client.call_api.return_value = malformed_page

        result = delete_experiment("churn", confirmed=True)

        assert result["error_code"] == "SDK_ERROR"
        assert "dependency response" in result["error"]
        kfp_client.delete_experiment.assert_not_called()

    @pytest.mark.parametrize("dependency", ["runs", "recurring_runs"])
    def test_missing_dependency_response_fails_closed(self, kfp_client, dependency):
        if dependency == "runs":
            kfp_client._backend.run_api.run_service_list_runs.return_value = None
        else:
            kfp_client._backend.run_api.api_client.call_api.return_value = None

        result = delete_experiment("churn", confirmed=True)

        assert result["error_code"] == "SDK_ERROR"
        assert "dependency response" in result["error"]
        kfp_client.delete_experiment.assert_not_called()

    def test_missing_experiment_id_fails_closed_before_dependency_checks(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment(experiment_id=None)

        result = delete_experiment("churn", confirmed=True)

        assert result["error_code"] == "PERMISSION_DENIED"
        kfp_client._backend.run_api.run_service_list_runs.assert_not_called()
        kfp_client.delete_experiment.assert_not_called()

    def test_confirm_deletes(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment()

        result = delete_experiment("churn", confirmed=True)

        assert result["data"]["deleted"] is True
        assert result["data"]["experiment_id"] == "e-1"
        kfp_client.delete_experiment.assert_called_once_with("churn")

    def test_missing_is_not_found(self, kfp_client):
        kfp_client.get_experiment.side_effect = NOT_FOUND
        assert delete_experiment("churn", confirmed=True)["error_code"] == "RESOURCE_NOT_FOUND"
        kfp_client.delete_experiment.assert_not_called()

    def test_other_namespace_is_refused(self, kfp_client):
        kfp_client.get_experiment.return_value = make_experiment(namespace="team-b")
        assert delete_experiment("churn", confirmed=True)["error_code"] == "PERMISSION_DENIED"
        kfp_client.delete_experiment.assert_not_called()

    def test_rejects_string_confirmed(self, kfp_client):
        assert delete_experiment("churn", confirmed="false")["error_code"] == "VALIDATION_ERROR"
        kfp_client.delete_experiment.assert_not_called()
