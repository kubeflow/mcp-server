# Copyright The Kubeflow Authors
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

"""Report Trainer keyword fallback ranks. Run with uv run python -m tests.eval.keyword_routing."""

from unittest.mock import patch

from kubeflow_mcp.core import dynamic_tools
from kubeflow_mcp.core.server import create_server

# Follow-up queries written after tuning the ranking on the original 23 requests.
QUERIES = [
    ("Can my cluster run a 70B model?", "pre_flight"),
    ("Do I have enough GPU memory to train mistral-7b?", "estimate_resources"),
    ("Which runtimes can I use for training?", "list_runtimes"),
    ("Get details of the torch-distributed runtime", "get_runtime"),
    ("Train my model from a custom container", "run_container_training"),
    ("Print the training output for job abc", "get_training_logs"),
    ("What events happened for job abc?", "get_training_events"),
    ("Wait for job abc to complete", "wait_for_training"),
    ("Remove training job abc", "delete_training_job"),
    ("Resume my suspended training job", "update_training_job"),
    ("Check the health of the server", "health_check"),
    ("List the Trainer CRDs installed", "inspect_crd"),
]


def main() -> None:
    """Print each ranking so the aggregate scores can be checked against the rows."""
    top_one = 0
    top_three = 0
    with (
        patch("kubeflow_mcp.core.policy._get_cached_policy", return_value={}),
        patch.object(dynamic_tools._embedding_cache, "get", return_value=(None, None)),
    ):
        create_server(clients=["trainer"], persona="platform-admin", mode="semantic")
        print("| Query | Expected tool | Rank | Returned tools (in order) |")
        print("| --- | --- | --- | --- |")
        for query, expected in QUERIES:
            result = dynamic_tools.find_tools(query, top_k=3)
            assert result["mode"] == "keyword_fallback", query
            names = [tool["name"] for tool in result["tools"]]
            rank = names.index(expected) + 1 if expected in names else None
            top_one += rank == 1
            top_three += rank is not None
            print(f"| {query} | {expected} | {rank or 'Miss'} | {', '.join(names)} |")
    print(f"\nTop-1: {top_one}/{len(QUERIES)}. Top-3: {top_three}/{len(QUERIES)}.")


if __name__ == "__main__":
    main()
