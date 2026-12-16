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

"""Namespace policy sweep: every pipelines tool checks the namespace it runs in."""

import pytest

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.pipelines import TOOLS
from kubeflow_mcp.pipelines.api._common import _get_experiment_api, check_run_namespace
from kubeflow_mcp.pipelines.conftest import (
    PIPELINE_CODE,
    RUN_ID,
    make_experiment,
    make_pipeline,
    make_run,
)

# Minimal valid arguments per tool, so each call reaches the namespace check.
CALLS = {
    "list_pipelines": {},
    "get_pipeline": {"name": "churn-prediction"},
    "list_pipeline_runs": {},
    "get_pipeline_run": {"run_id": RUN_ID},
    "get_pipeline_logs": {"run_id": RUN_ID},
    "create_pipeline_run": {"pipeline": "churn-prediction"},
    "stop_pipeline_run": {"run_id": RUN_ID},
    "retry_pipeline_run": {"run_id": RUN_ID},
    "list_experiments": {},
    "get_experiment": {"name": "churn"},
    "create_experiment": {"name": "churn"},
    "delete_experiment": {"name": "churn"},
    "create_pipeline": {"name": "churn-prediction", "pipeline_code": PIPELINE_CODE},
    "delete_pipeline": {"name": "churn-prediction"},
}
TOOLS_BY_NAME = {t.__name__: t for t in TOOLS}


def test_sweep_covers_every_tool():
    assert set(CALLS) == set(TOOLS_BY_NAME)


@pytest.fixture
def allowlist(kfp_client, monkeypatch):
    monkeypatch.setattr("kubeflow_mcp.core.policy.get_allowed_namespaces", lambda: ["team-a"])
    kfp_client.get_pipeline.return_value = make_pipeline()
    kfp_client.get_run.return_value = make_run("FAILED")
    kfp_client.get_experiment.return_value = make_experiment()
    return kfp_client


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_disallowed_namespace_is_refused_before_any_call(allowlist, tool):
    result = TOOLS_BY_NAME[tool](namespace="team-b", **CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED", result
    assert allowlist.namespaces == []


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_default_namespace_is_checked_and_used(allowlist, monkeypatch, tool):
    # The default resolves to a namespace outside the allowlist: omitting
    # namespace must not slip past the policy.
    monkeypatch.setattr(
        "kubeflow_mcp.pipelines.api._common.get_pipelines_effective_namespace",
        lambda namespace=None: namespace or "team-b",
    )

    result = TOOLS_BY_NAME[tool](**CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED", result
    assert allowlist.namespaces == []


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_allowed_default_is_the_namespace_the_client_uses(allowlist, tool):
    TOOLS_BY_NAME[tool](**CALLS[tool])

    assert allowlist.namespaces == ["team-a"]


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_malformed_namespace_is_rejected(kfp_client, tool):
    result = TOOLS_BY_NAME[tool](namespace="Bad_NS!", **CALLS[tool])

    assert result["error_code"] == "VALIDATION_ERROR", result
    assert kfp_client.namespaces == []


def test_unresolvable_default_fails_closed(kfp_client, monkeypatch):
    def boom(namespace=None):
        raise RuntimeError("no kubeconfig")

    monkeypatch.setattr(
        "kubeflow_mcp.pipelines.api._common.get_pipelines_effective_namespace", boom
    )

    result = TOOLS_BY_NAME["list_pipelines"]()

    assert result["error_code"] == "PERMISSION_DENIED"
    assert kfp_client.namespaces == []


RUN_TOOLS = ["get_pipeline_run", "get_pipeline_logs", "stop_pipeline_run", "retry_pipeline_run"]


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_run_in_different_namespace_is_refused(kfp_client, tool):
    from types import SimpleNamespace

    kfp_client.get_run.return_value = make_run("FAILED")
    kfp_client._backend.experiment_api.experiment_service_get_experiment.return_value = (
        SimpleNamespace(experiment_id="e-1", namespace="team-b")
    )

    result = TOOLS_BY_NAME[tool](namespace="team-a", **CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED"
    assert f"Run '{RUN_ID}' is not in namespace 'team-a'" in result["error"]


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_experiment_lookup_error_fails_closed(kfp_client, tool):
    """When the experiment API raises, the call must be refused (fail-closed)."""
    from kubeflow_mcp.pipelines.conftest import ApiException

    kfp_client.get_run.return_value = make_run("FAILED")
    kfp_client._backend.experiment_api.experiment_service_get_experiment.side_effect = ApiException(
        500, "Internal Server Error"
    )

    result = TOOLS_BY_NAME[tool](namespace="team-a", **CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED"
    assert "experiment lookup failed" in result["error"]


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_missing_experiment_id_fails_closed(kfp_client, tool):
    """Runs without experiment_id must be refused (fail-closed)."""

    run = make_run("FAILED")
    run.experiment_id = None
    kfp_client.get_run.return_value = run

    result = TOOLS_BY_NAME[tool](namespace="team-a", **CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED"
    assert "no experiment association" in result["error"]


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_empty_experiment_ns_with_allowlist_fails_closed(kfp_client, monkeypatch, tool):
    """Empty experiment namespace + namespace allowlist → refuse (fail-closed)."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        "kubeflow_mcp.pipelines.api._common.get_allowed_namespaces", lambda: ["team-a"]
    )
    kfp_client.get_run.return_value = make_run("FAILED")
    kfp_client._backend.experiment_api.experiment_service_get_experiment.return_value = (
        SimpleNamespace(experiment_id="e-1", namespace="")
    )

    result = TOOLS_BY_NAME[tool](namespace="team-a", **CALLS[tool])

    assert result["error_code"] == "PERMISSION_DENIED"
    assert "no experiment namespace" in result["error"]


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_empty_experiment_ns_without_allowlist_succeeds(kfp_client, tool):
    """Empty experiment namespace without allowlist → allow (single-user KFP)."""
    from types import SimpleNamespace

    kfp_client.get_run.return_value = make_run("FAILED")
    kfp_client._backend.experiment_api.experiment_service_get_experiment.return_value = (
        SimpleNamespace(experiment_id="e-1", namespace="")
    )

    result = TOOLS_BY_NAME[tool](namespace="team-a", **CALLS[tool])

    # Should NOT get PERMISSION_DENIED from namespace check.
    assert result.get("error_code") != "PERMISSION_DENIED" or "not in namespace" not in result.get(
        "error", ""
    )


@pytest.mark.parametrize("backend", [None, object()])
def test_get_experiment_api_falls_back_to_legacy_client(backend):
    from types import SimpleNamespace

    legacy_client = object()
    client = SimpleNamespace(kfp_client=legacy_client)
    if backend is not None:
        client._backend = backend

    assert _get_experiment_api(client) is legacy_client


@pytest.mark.parametrize(
    ("experiment_namespace", "expected_error"),
    [("team-a", None), ("team-b", ErrorCode.PERMISSION_DENIED)],
)
def test_check_run_namespace_supports_legacy_dict_responses(experiment_namespace, expected_error):
    from types import SimpleNamespace
    from unittest.mock import Mock

    legacy_api = SimpleNamespace(
        get_experiment=Mock(return_value={"namespace": experiment_namespace})
    )
    client = SimpleNamespace(kfp_client=legacy_api)
    run = {"run_id": "run-1", "experiment_id": "exp-1"}

    result = check_run_namespace(client, run, "team-a")

    legacy_api.get_experiment.assert_called_once_with(experiment_id="exp-1")
    if expected_error is None:
        assert result is None
    else:
        assert result is not None
        assert result.error_code == expected_error


def test_check_run_namespace_legacy_lookup_failure_fails_closed():
    from types import SimpleNamespace
    from unittest.mock import Mock

    legacy_api = SimpleNamespace(get_experiment=Mock(side_effect=RuntimeError("lookup failed")))
    client = SimpleNamespace(kfp_client=legacy_api)

    result = check_run_namespace(client, {"run_id": "run-1", "experiment_id": "exp-1"}, "team-a")

    assert result is not None
    assert result.error_code == ErrorCode.PERMISSION_DENIED
    assert "experiment lookup failed" in result.error


def test_check_run_namespace_missing_legacy_namespace_fails_closed(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setattr(
        "kubeflow_mcp.pipelines.api._common.get_allowed_namespaces", lambda: ["team-a"]
    )
    legacy_api = SimpleNamespace(get_experiment=Mock(return_value={"experiment_id": "exp-1"}))
    client = SimpleNamespace(kfp_client=legacy_api)

    result = check_run_namespace(client, {"run_id": "run-1", "experiment_id": "exp-1"}, "team-a")

    assert result is not None
    assert result.error_code == ErrorCode.PERMISSION_DENIED
    assert "no experiment namespace" in result.error
