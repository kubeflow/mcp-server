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

"""Namespace sweep for every Kubernetes-backed semantic tool."""

from typing import Any
from unittest.mock import patch

import pytest

from kubeflow_mcp.common.types import ToolError as ToolErrorModel
from kubeflow_mcp.semantic import TOOLS
from kubeflow_mcp.semantic.api import _common, discovery, lifecycle, monitoring
from kubeflow_mcp.semantic.conftest import sample_connection, sample_ossie

# All 7 Kubernetes CRD tools must enforce check_namespace_allowed() before any K8s call.
K8S_TOOL_CASES: list[tuple[Any, dict[str, Any]]] = [
    (discovery.list_semantic_models, {}),
    (discovery.get_semantic_model, {"name": "retail"}),
    (monitoring.check_semantic_drift, {"name": "retail"}),
    (monitoring.get_semantic_model_events, {"name": "retail"}),
    (
        lifecycle.create_semantic_model,
        {
            "name": "retail",
            "connection": sample_connection(),
            "ossie": sample_ossie(),
            "confirmed": True,
        },
    ),
    (
        lifecycle.update_semantic_model,
        {"name": "retail", "connection": sample_connection(), "confirmed": True},
    ),
    (lifecycle.delete_semantic_model, {"name": "retail", "confirmed": True}),
]

# The 4 query-plane tools target the server-configured Semantic Server REST URL directly.
REST_ONLY_TOOLS = {
    "list_semantic_metrics",
    "list_semantic_dimensions",
    "preview_semantic_sql",
    "query_semantic_metric",
}


def _denied(*_args: Any, **_kwargs: Any) -> ToolErrorModel:
    return ToolErrorModel(error="namespace blocked", error_code="PERMISSION_DENIED")


def test_sweep_accounts_for_every_registered_tool() -> None:
    swept = {tool.__name__ for tool, _kwargs in K8S_TOOL_CASES}
    assert swept | REST_ONLY_TOOLS == {t.__name__ for t in TOOLS}
    assert not (swept & REST_ONLY_TOOLS)


@pytest.mark.parametrize(
    ("tool", "kwargs"),
    K8S_TOOL_CASES,
    ids=[t.__name__ for t, _k in K8S_TOOL_CASES],
)
class TestNamespaceEnforcement:
    def test_denied_namespace_is_refused(self, tool: Any, kwargs: dict[str, Any]) -> None:
        with patch.object(_common, "check_namespace_allowed", _denied):
            out = tool(namespace="forbidden-ns", **kwargs)
        assert out["success"] is False
        assert out["error_code"] == "PERMISSION_DENIED"

    def test_omitted_namespace_still_checked(self, tool: Any, kwargs: dict[str, Any]) -> None:
        with (
            patch.object(_common, "get_semantic_effective_namespace", return_value="default"),
            patch.object(_common, "check_namespace_allowed", side_effect=_denied) as ns_check,
        ):
            out = tool(**kwargs)
        ns_check.assert_called_once_with("default")
        assert out["success"] is False
        assert out["error_code"] == "PERMISSION_DENIED"

    def test_denial_happens_before_any_k8s_call(self, tool: Any, kwargs: dict[str, Any]) -> None:
        with (
            patch.object(_common, "check_namespace_allowed", _denied),
            patch("kubeflow_mcp.semantic.api.discovery.get_custom_objects_api") as disc_api,
            patch("kubeflow_mcp.semantic.api.monitoring.get_custom_objects_api") as mon_api,
            patch("kubeflow_mcp.semantic.api.monitoring.get_core_v1_api") as core_api,
            patch("kubeflow_mcp.semantic.api.lifecycle.get_custom_objects_api") as life_api,
        ):
            tool(namespace="forbidden-ns", **kwargs)
        disc_api.assert_not_called()
        mon_api.assert_not_called()
        core_api.assert_not_called()
        life_api.assert_not_called()
