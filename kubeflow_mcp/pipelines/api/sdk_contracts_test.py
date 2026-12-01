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

"""Pin the parts of the Kubeflow SDK and kfp that the pipelines tools rely on.

These run only where the ``kubeflow[pipelines]`` extra is installed; without ``kfp``
the whole module is skipped. A failure here means an SDK upgrade changed something
the tools call, so fix the tools rather than this test.
"""

import inspect

import pytest

pytest.importorskip("kfp")
kfp_server_api = pytest.importorskip("kfp_server_api")

from kubeflow.pipelines import KubernetesBackendConfig, PipelinesClient  # noqa: E402


def _params(method) -> list[str]:
    return list(inspect.signature(method).parameters)


class TestPipelinesClient:
    def test_backend_config_takes_the_fields_we_pass(self):
        config = KubernetesBackendConfig(base_url=None, user_token=None, namespace="ns")
        assert config.namespace == "ns"

    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("list_pipelines", ["self", "page_token", "page_size"]),
            ("get_pipeline", ["self", "name"]),
            ("get_pipeline_version", ["self", "name", "version"]),
            ("list_pipeline_versions", ["self", "name", "page_token", "page_size"]),
            ("get_experiment", ["self", "name"]),
            ("get_run", ["self", "run_id"]),
            (
                "list_runs",
                ["self", "pipeline", "experiment", "status", "page_token", "page_size"],
            ),
            ("run", ["self", "pipeline", "params", "name", "experiment", "version"]),
            ("list_experiments", ["self", "page_token", "page_size"]),
            ("create_experiment", ["self", "name", "description"]),
            ("delete_experiment", ["self", "name"]),
            ("upload_pipeline", ["self", "pipeline", "name", "version", "description"]),
            ("delete_pipeline", ["self", "name", "version", "force"]),
        ],
    )
    def test_method_signatures(self, method, params):
        assert _params(getattr(PipelinesClient, method)) == params

    def test_kfp_client_is_a_property(self):
        assert isinstance(PipelinesClient.kfp_client, property)

    def test_backend_service_api_methods(self):
        # Lifecycle, run listing, and namespace checks call the backend service APIs directly.
        assert "run_id" in _params(kfp_server_api.RunServiceApi.run_service_terminate_run)
        assert "run_id" in _params(kfp_server_api.RunServiceApi.run_service_retry_run)
        assert hasattr(kfp_server_api.RunServiceApi, "run_service_list_runs")
        assert "experiment_id" in _params(
            kfp_server_api.ExperimentServiceApi.experiment_service_get_experiment
        )

    def test_run_service_list_runs_accepts_sort_by_created_at_desc(self):
        # PipelinesClient.list_runs omits sort_by, so list_pipeline_runs calls
        # RunServiceApi.run_service_list_runs with sort_by='created_at desc'.
        captured: dict[str, object] = {}

        class _StubApiClient:
            def select_header_accept(self, accepts):
                return accepts[0]

            def call_api(self, resource_path, method, *args, **kwargs):
                captured["resource_path"] = resource_path
                captured["method"] = method
                captured["query_params"] = dict(args[1]) if len(args) > 1 else {}
                return kfp_server_api.V2beta1ListRunsResponse(runs=[])

        api = kfp_server_api.RunServiceApi(api_client=_StubApiClient())
        api.run_service_list_runs(
            namespace="team-a",
            experiment_id="e-1",
            page_token="",
            page_size=5,
            sort_by="created_at desc",
            filter='{"predicates": [{"operation": "EQUALS", "key": "state", "stringValue": "FAILED"}]}',
        )

        assert captured["resource_path"] == "/apis/v2beta1/runs"
        assert captured["method"] == "GET"
        assert captured["query_params"]["sort_by"] == "created_at desc"
        assert captured["query_params"]["namespace"] == "team-a"
        assert captured["query_params"]["page_size"] == 5


class TestModels:
    @pytest.mark.parametrize(
        ("model", "fields"),
        [
            (
                "V2beta1Pipeline",
                {"pipeline_id", "display_name", "description", "namespace", "created_at"},
            ),
            ("V2beta1PipelineVersion", {"pipeline_version_id", "display_name", "created_at"}),
            (
                "V2beta1Run",
                {
                    "run_id",
                    "display_name",
                    "state",
                    "experiment_id",
                    "pipeline_version_reference",
                    "runtime_config",
                    "run_details",
                    "error",
                    "created_at",
                    "finished_at",
                },
            ),
            (
                "V2beta1PipelineTaskDetail",
                {"display_name", "state", "pod_name", "child_tasks", "error"},
            ),
            ("V2beta1ListRunsResponse", {"runs", "next_page_token", "total_size"}),
            (
                "V2beta1Experiment",
                {
                    "experiment_id",
                    "display_name",
                    "description",
                    "namespace",
                    "storage_state",
                    "created_at",
                    "last_run_created_at",
                },
            ),
            ("V2beta1ListExperimentsResponse", {"experiments", "next_page_token", "total_size"}),
        ],
    )
    def test_fields_the_serializers_read(self, model, fields):
        assert fields <= set(getattr(kfp_server_api, model).openapi_types)


class TestCompiler:
    """create_pipeline's compile worker relies on these."""

    def test_compile_takes_a_function_and_a_path(self):
        from kfp import compiler

        assert _params(compiler.Compiler.compile)[:3] == ["self", "pipeline_func", "package_path"]

    def test_pipelines_are_graph_components(self):
        from kfp import dsl
        from kfp.dsl import graph_component

        @dsl.component
        def step(x: int):
            pass

        @dsl.pipeline
        def one_step():
            step(x=1)

        assert isinstance(one_step, graph_component.GraphComponent)

    def test_default_base_image_matches(self):
        from kfp.dsl import component_factory

        from kubeflow_mcp.pipelines.api._compile import KFP_DEFAULT_BASE_IMAGE

        assert component_factory._DEFAULT_BASE_IMAGE == KFP_DEFAULT_BASE_IMAGE

    def test_allowed_dsl_and_kubernetes_names_exist(self):
        from kfp import dsl, kubernetes

        from kubeflow_mcp.pipelines.api import _compile

        for name in _compile._DSL_NAMES:
            assert hasattr(dsl, name), name
        for name in _compile._KUBERNETES_NAMES:
            assert hasattr(kubernetes, name), name

    def test_task_methods_exist(self):
        from kfp.dsl import pipeline_task

        from kubeflow_mcp.pipelines.api import _compile

        for name in _compile._TASK_METHODS:
            assert hasattr(pipeline_task.PipelineTask, name), name
