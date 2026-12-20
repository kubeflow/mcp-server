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

"""Ranking and comparison against the fake Katib API."""

from typing import Any
from unittest.mock import patch

import pytest
from kubernetes.client.exceptions import ApiException

from kubeflow_mcp.common.constants import TOOL_NEXT_HINTS
from kubeflow_mcp.optimizer.api import (
    compare_trials,
    get_best_trial,
    get_successful_trials,
    rank_trials,
)
from kubeflow_mcp.optimizer.conftest import NAMESPACE, FakeKatib, experiment_cr, metric, trial_cr


def test_rank_before_limiting_even_beyond_the_list_cap(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr(max_trials=600))
    katib.add_trials(
        *(
            trial_cr(f"t-{i:03d}", "Complete", metrics=[metric(latest=str(i / 1000))])
            for i in range(600, 0, -1)
        )
    )
    data = rank_trials("exp-1", top_k=3)["data"]
    assert [(r["rank"], r["name"], r["score"]) for r in data["trials"]] == [
        (1, "t-600", 0.6),
        (2, "t-599", 0.599),
        (3, "t-598", 0.598),
    ]
    assert data["total"] == 600
    assert [op for op, _ in katib.custom.calls] == ["get", "list"]
    assert len(rank_trials("exp-1", top_k=900)["data"]["trials"]) == 500
    assert get_successful_trials("exp-1", limit=1)["data"]["trials"][0]["name"] == "t-001"


@pytest.mark.parametrize(
    "strategy,winner,score", [(None, "a", 0), ("latest", "b", 2), ("max", "b", 3)]
)
def test_minimize_uses_configured_statistic(
    katib: FakeKatib, strategy: str | None, winner: str, score: float
) -> None:
    objective: dict[str, Any] = {"type": "minimize", "objectiveMetricName": "loss"}
    if strategy:
        objective["metricStrategies"] = [{"name": "loss", "value": strategy}]
    katib.add_experiment(experiment_cr(objective=objective))
    katib.add_trials(
        trial_cr(
            "a", "Complete", metrics=[{"name": "loss", "min": "0", "latest": "10", "max": "12"}]
        ),
        trial_cr(
            "b", "Complete", metrics=[{"name": "loss", "min": "1", "latest": "2", "max": "3"}]
        ),
    )
    ranked = rank_trials("exp-1")["data"]
    assert ranked["strategy"] == (strategy or "min")
    assert ranked["trials"][0]["name"] == winner
    assert ranked["trials"][0]["score"] == score
    assert compare_trials("exp-1", ["b", "a"])["data"]["best_trials"] == [winner]


def test_additional_metric_needs_direction_and_uses_its_own_strategy(katib: FakeKatib) -> None:
    katib.add_experiment(
        experiment_cr(
            objective={
                "type": "maximize",
                "objectiveMetricName": "accuracy",
                "additionalMetricNames": ["loss"],
                "metricStrategies": [{"name": "loss", "value": "latest"}],
            }
        )
    )
    katib.add_trials(
        trial_cr("a", "Complete", metrics=[metric(), metric("loss", "10")]),
        trial_cr("b", "Complete", metrics=[metric(), {**metric("loss", "0.2"), "max": "12"}]),
    )
    assert rank_trials("exp-1", metric="loss")["error_code"] == "VALIDATION_ERROR"
    assert (
        rank_trials("exp-1", metric="typo", direction="maximize")["error_code"]
        == "VALIDATION_ERROR"
    )
    data = rank_trials("exp-1", metric="loss", direction="minimize")["data"]
    assert data["metric"] == "loss"
    assert [t["score"] for t in data["trials"]] == [0.2, 10]


def test_no_eligible_trials_and_invalid_scores(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr())
    assert rank_trials("exp-1")["data"]["total"] == 0
    katib.add_trials(
        trial_cr("failed", "Failed", metrics=[metric()]),
        trial_cr("pending"),
        trial_cr("missing", "Complete", metrics=[metric("loss")]),
        trial_cr("no-max", "Complete", metrics=[{"name": "accuracy", "latest": "1"}]),
        *(
            trial_cr(f"bad-{i}", "Complete", metrics=[metric(latest=v)])
            for i, v in enumerate(["NaN", "inf", "-inf", "unknown"])
        ),
    )
    data = rank_trials("exp-1")["data"]
    assert data["trials"] == []
    assert data["excluded"] == {"not_successful": 2, "missing_or_invalid_metric": 6}
    comparison = compare_trials("exp-1", ["failed", "no-max"])["data"]
    assert comparison["best_trials"] == []
    assert all(row["gap_to_best"] is None for row in comparison["trials"])


def test_ties_are_stable_and_comparison_respects_input_order(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr())
    katib.add_trials(
        trial_cr("z", "Complete", created="2026-10-01T00:00:00Z", metrics=[metric()]),
        trial_cr("b", "Complete", metrics=[metric()]),
        trial_cr("a", "Complete", metrics=[metric()]),
    )
    assert [t["name"] for t in rank_trials("exp-1")["data"]["trials"]] == ["z", "a", "b"]
    assert compare_trials("exp-1", ["b", "a"])["data"]["best_trials"] == ["b", "a"]


def test_compare_only_selected_trials_and_show_differences(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr())
    katib.add_trials(
        trial_cr("other", "Complete", metrics=[metric(latest="1")]),
        trial_cr(
            "a", "Complete", params={"lr": "0.01", "seed": "0"}, metrics=[metric(latest="0.9")]
        ),
        trial_cr(
            "b",
            "Complete",
            params={"lr": "0.02", "seed": "0", "layers": "3"},
            metrics=[metric(latest="0.7")],
        ),
        trial_cr("running", params={"lr": "0.01", "seed": "0"}, metrics=[metric(latest="0.99")]),
    )
    result = compare_trials("exp-1", ["b", "running", "a"], namespace="team-a")["data"]
    assert result["best_trials"] == ["a"]
    assert result["varying_parameters"] == ["layers", "lr"]
    rows = result["trials"]
    assert [r["name"] for r in rows] == ["b", "running", "a"]
    assert rows[0]["parameters"]["layers"] == "3"
    assert rows[0]["gap_to_best"] == pytest.approx(0.2)
    assert rows[1]["metrics"][0]["latest"] == "0.99"
    assert rows[1]["score"] is None and rows[1]["gap_to_best"] is None
    assert rows[2]["gap_to_best"] == 0
    assert [(op, kwargs["namespace"]) for op, kwargs in katib.custom.calls] == [
        ("get", "team-a"),
        ("list", "team-a"),
    ]


@pytest.mark.parametrize("namespace", [None, "team-a"])
def test_results_preserve_namespace_through_follow_up_calls(
    katib: FakeKatib, namespace: str | None
) -> None:
    katib.add_experiment(experiment_cr())
    katib.add_trials(
        trial_cr("a", "Complete", metrics=[metric()]),
        trial_cr("b", "Complete", metrics=[metric()]),
    )
    expected = namespace or NAMESPACE
    ranked = rank_trials("exp-1", namespace=namespace)["data"]
    assert ranked["namespace"] == expected
    compared = compare_trials(
        ranked["experiment"],
        [trial["name"] for trial in ranked["trials"]],
        namespace=ranked["namespace"],
    )["data"]
    assert compared["namespace"] == expected
    assert get_best_trial(compared["experiment"], namespace=compared["namespace"])["success"]
    assert [kw["namespace"] for _, kw in katib.custom.calls] == [expected] * 5
    assert (
        "compare_trials(name, trial_names, namespace=data.namespace)"
        in TOOL_NEXT_HINTS["rank_trials"]
    )
    assert "get_best_trial(name, namespace=data.namespace)" in TOOL_NEXT_HINTS["compare_trials"]


def test_policy_and_reads_use_one_default_namespace(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr())
    with (
        patch("kubeflow_mcp.core.policy.get_allowed_namespaces", return_value=["team-a"]),
        patch(
            "kubeflow_mcp.common.utils.get_optimizer_effective_namespace",
            side_effect=["team-a", "team-b"],
        ) as resolve,
    ):
        result = rank_trials("exp-1")
    resolve.assert_called_once()
    assert result["data"]["namespace"] == "team-a"
    assert [kw["namespace"] for _, kw in katib.custom.calls] == ["team-a", "team-a"]


@pytest.mark.parametrize("case", ["recreated", "orphan", "missing_uid", "non_controller"])
def test_refuse_unverified_trial_ownership(katib: FakeKatib, case: str) -> None:
    experiment = katib.add_experiment(experiment_cr())
    trial = trial_cr("b", "Complete", metrics=[metric(latest="1")])
    if case == "recreated":
        # The label and name still match, but a replacement owns this trial.
        trial["metadata"]["ownerReferences"][0]["uid"] = "uid-replacement"
    elif case == "non_controller":
        trial["metadata"]["ownerReferences"][0]["controller"] = False
    elif case == "orphan":
        del trial["metadata"]["ownerReferences"]
    else:
        del experiment["metadata"]["uid"]
    katib.add_trials(trial_cr("a", "Complete", metrics=[metric()]), trial)
    for result in [rank_trials("exp-1"), compare_trials("exp-1", ["a", "b"])]:
        assert result["success"] is False
        assert result["error_code"] == "VALIDATION_ERROR"
        assert "ownership" in result["error"]
        assert "retry" in result["hint"].lower()


def test_trials_cannot_be_read_across_experiments(katib: FakeKatib) -> None:
    katib.add_experiment(experiment_cr())
    katib.add_trials(
        trial_cr("a", "Complete", metrics=[metric()]),
        trial_cr("foreign", "Complete", experiment="other", metrics=[metric(latest="1")]),
    )
    assert rank_trials("exp-1")["data"]["total"] == 1
    result = compare_trials("exp-1", ["a", "foreign"])
    assert result["error_code"] == "RESOURCE_NOT_FOUND"
    assert "foreign" in result["error"]


@pytest.mark.parametrize(
    "names", [[], ["a"], ["a", "a"], ["a", "Bad!"], [f"t{i}" for i in range(21)]]
)
def test_bad_selection_never_reads_cluster(katib: FakeKatib, names: list[str]) -> None:
    assert compare_trials("exp-1", names)["error_code"] == "VALIDATION_ERROR"
    assert not katib.custom.calls


@pytest.mark.parametrize("limit", [0, -1, True, 2.5, "3"])
def test_bad_top_k_never_reads_cluster(katib: FakeKatib, limit: Any) -> None:
    assert rank_trials("exp-1", top_k=limit)["error_code"] == "VALIDATION_ERROR"
    assert not katib.custom.calls


def test_missing_experiment_and_permissions(
    katib: FakeKatib, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rank_trials("absent")["error_code"] == "RESOURCE_NOT_FOUND"
    assert compare_trials("absent", ["a", "b"])["error_code"] == "RESOURCE_NOT_FOUND"
    katib.add_experiment(experiment_cr())

    def forbidden(**kwargs: Any) -> None:
        raise ApiException(status=403)

    monkeypatch.setattr(katib.custom, "list_namespaced_custom_object", forbidden)
    assert rank_trials("exp-1")["error_code"] == "PERMISSION_DENIED"
    assert compare_trials("exp-1", ["a", "b"])["error_code"] == "PERMISSION_DENIED"


def test_missing_trial_api_does_not_misreport_experiment(
    katib: FakeKatib, monkeypatch: pytest.MonkeyPatch
) -> None:
    katib.add_experiment(experiment_cr())

    def missing_api(**kwargs: Any) -> None:
        raise ApiException(status=404, reason="Trial API missing")

    monkeypatch.setattr(katib.custom, "list_namespaced_custom_object", missing_api)
    for result in [rank_trials("exp-1"), compare_trials("exp-1", ["a", "b"])]:
        assert result["error_code"] == "SDK_ERROR"
        assert "Trial API missing" in result["error"]


@pytest.mark.parametrize(
    "objective",
    [
        {},
        {"objectiveMetricName": "accuracy", "type": "unknown"},
        {
            "objectiveMetricName": "accuracy",
            "type": "maximize",
            "metricStrategies": [{"name": "accuracy", "value": "avg"}],
        },
    ],
)
def test_invalid_scoring_rule_stops_before_listing_trials(
    katib: FakeKatib, objective: dict[str, Any]
) -> None:
    katib.add_experiment(experiment_cr(objective=objective))
    assert rank_trials("exp-1")["error_code"] == "VALIDATION_ERROR"
    assert compare_trials("exp-1", ["a", "b"])["error_code"] == "VALIDATION_ERROR"
    assert [op for op, _ in katib.custom.calls] == ["get", "get"]
