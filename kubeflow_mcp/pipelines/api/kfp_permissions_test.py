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

"""Pin ``PIPELINES_API_PERMISSIONS`` to the KFP calls the tools really make (#691).

The tools run through the real ``PipelinesClient``, whose KFP service APIs are swapped
for a fake that records each call. Every recorded call must be one the table checks.
The table may check more than one path makes (``create_experiment`` only reads the
experiment back when it already exists). Runs only where the ``kubeflow[pipelines]``
extra is installed, like ``sdk_contracts_test.py``.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("kfp")
kfp_server_api = pytest.importorskip("kfp_server_api")

from kfp.kubeflow_client.api.pipelines_client import PipelinesClient  # noqa: E402
from kfp.kubeflow_client.backends.kubernetes.backend import KubernetesBackend  # noqa: E402

import kubeflow_mcp.pipelines as pipelines_client  # noqa: E402
from kubeflow_mcp.core.authz import required_checks  # noqa: E402
from kubeflow_mcp.pipelines.api import authoring, discovery, experiments, runs  # noqa: E402

NS = "team-a"

# KFP service method -> the (verb, resource) the KFP API server checks for it.
_CHECKED_AS = {
    "pipeline_service_list_pipelines": ("list", "pipelines"),
    "pipeline_service_get_pipeline": ("get", "pipelines"),
    "pipeline_service_list_pipeline_versions": ("list", "pipelines"),
    "pipeline_service_get_pipeline_version": ("get", "pipelines"),
    "pipeline_service_delete_pipeline": ("delete", "pipelines"),
    "pipeline_service_delete_pipeline_version": ("delete", "pipelines"),
    "experiment_service_list_experiments": ("list", "experiments"),
    "experiment_service_get_experiment": ("get", "experiments"),
    "experiment_service_create_experiment": ("create", "experiments"),
    "experiment_service_delete_experiment": ("delete", "experiments"),
    "run_service_create_run": ("create", "runs"),
}


class _RecordingApi:
    """Answers any KFP service call with a plausible object and records its name."""

    def __init__(self, calls: list[str], experiment_exists: bool) -> None:
        self._calls = calls
        self._experiment_exists = experiment_exists

    def __getattr__(self, method: str):
        def call(*args, **kwargs):
            self._calls.append(method)
            return self._answer(method)

        return call

    def _answer(self, method: str):
        pipeline = kfp_server_api.V2beta1Pipeline(pipeline_id="pid", display_name="p", namespace=NS)
        version = kfp_server_api.V2beta1PipelineVersion(
            pipeline_id="pid", pipeline_version_id="vid", display_name="v1"
        )
        experiment = kfp_server_api.V2beta1Experiment(
            experiment_id="eid", display_name="e", namespace=NS
        )
        return {
            "pipeline_service_list_pipelines": SimpleNamespace(pipelines=[pipeline]),
            "pipeline_service_get_pipeline": pipeline,
            "pipeline_service_get_pipeline_version": version,
            "pipeline_service_list_pipeline_versions": SimpleNamespace(
                pipeline_versions=[version], next_page_token=""
            ),
            "experiment_service_list_experiments": SimpleNamespace(
                experiments=[experiment] if self._experiment_exists else []
            ),
            "experiment_service_get_experiment": experiment,
            "experiment_service_create_experiment": experiment,
            "run_service_create_run": kfp_server_api.V2beta1Run(
                run_id="rid", display_name="r", experiment_id="eid"
            ),
        }.get(method)


def _client(calls: list[str], experiment_exists: bool) -> PipelinesClient:
    backend = object.__new__(KubernetesBackend)
    backend._namespace = NS
    api = _RecordingApi(calls, experiment_exists)
    backend._pipelines_api = backend._experiment_api = backend._run_api = api
    client = object.__new__(PipelinesClient)
    client._backend = backend
    client._kfp_client_instance = None
    return client


@pytest.mark.parametrize(
    ("tool", "arguments", "experiment_exists"),
    [
        (runs.create_pipeline_run, {"pipeline": "p"}, True),
        (runs.create_pipeline_run, {"pipeline": "p", "version": "v1", "experiment": "e"}, True),
        (discovery.get_pipeline, {"name": "p"}, True),
        (authoring.delete_pipeline, {"name": "p"}, True),
        (authoring.delete_pipeline, {"name": "p", "version": "v1"}, True),
        (experiments.get_experiment, {"name": "e"}, True),
        (experiments.create_experiment, {"name": "e"}, False),
        (experiments.create_experiment, {"name": "e"}, True),
        (experiments.delete_experiment, {"name": "e"}, True),
    ],
)
def test_table_checks_every_kfp_call_the_tool_makes(
    monkeypatch, tool, arguments, experiment_exists
):
    calls: list[str] = []
    client = _client(calls, experiment_exists)
    for module in (runs, discovery, authoring, experiments):
        monkeypatch.setattr(module, "get_pipelines_client", lambda namespace: client)
    monkeypatch.setattr(
        "kubeflow_mcp.pipelines.api._common.get_pipelines_effective_namespace",
        lambda namespace=None: namespace or NS,
    )
    monkeypatch.setattr("kubeflow_mcp.core.policy.get_allowed_namespaces", lambda: None)

    arguments = {**arguments, "namespace": NS}
    confirmed = {"confirmed": True} if "confirmed" in tool.__code__.co_varnames else {}
    result = tool(**arguments, **confirmed)
    assert result["success"] is True, result

    made = {_CHECKED_AS[m] for m in calls}
    checks = required_checks(
        pipelines_client.PIPELINES_API_PERMISSIONS[tool.__name__], arguments, lambda ns: ns
    )
    assert made <= {(c.permission.verb, c.permission.resource) for c in checks}
