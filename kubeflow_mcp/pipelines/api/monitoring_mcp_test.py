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

"""MCP-boundary tests for get_pipeline_logs argument validation."""

import pytest
from fastmcp import Client

from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.server import create_server
from kubeflow_mcp.pipelines.conftest import RUN_ID, make_run


async def _call_get_pipeline_logs(kfp_client, since_seconds):
    previous = get_effective_persona()
    try:
        kfp_client.get_run.return_value = make_run(tasks=[])
        async with Client(create_server(clients=["pipelines"], persona="platform-admin")) as client:
            return await client.call_tool(
                "get_pipeline_logs",
                {"run_id": RUN_ID, "since_seconds": since_seconds},
                raise_on_error=False,
            )
    finally:
        set_effective_persona(previous)


@pytest.mark.parametrize("since_seconds", [True, "60"])
async def test_mcp_boundary_rejects_non_integer_since_seconds(kfp_client, since_seconds):
    result = await _call_get_pipeline_logs(kfp_client, since_seconds)

    assert not result.is_error
    assert result.structured_content["error_code"] == "VALIDATION_ERROR"
    assert "positive integer" in result.structured_content["error"]
    kfp_client.get_run.assert_not_called()


async def test_mcp_boundary_accepts_integer_since_seconds(kfp_client):
    result = await _call_get_pipeline_logs(kfp_client, 60)

    assert not result.is_error
    assert result.structured_content["data"]["pods"] == []
    kfp_client.get_run.assert_called_once_with(RUN_ID)
