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

"""Rank and compare trials within a single Katib experiment."""

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import StrictInt

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, ToolResponse
from kubeflow_mcp.core.security import validate_k8s_name
from kubeflow_mcp.optimizer.api import _katib
from kubeflow_mcp.optimizer.api._common import (
    MAX_LIST_LIMIT,
    check_optimizer_namespace,
    collection_error,
    experiment_error,
    is_request_timeout,
)
from kubeflow_mcp.optimizer.types import TRIAL_SUCCEEDED, trial_to_dict

_MAX_COMPARISON = 20


def _invalid(message: str) -> ToolError:
    return ToolError(error=message, error_code=ErrorCode.VALIDATION_ERROR)


@dataclass(frozen=True)
class _Scoring:
    metric: str
    direction: str
    strategy: str

    def score(self, trial: dict[str, Any]) -> float | None:
        """Use only the configured observation. A different statistic could change the winner."""
        for metric in trial["metrics"]:
            if metric["name"] == self.metric:
                raw = metric[self.strategy]
                if isinstance(raw, bool):
                    return None
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    return None
                return value if math.isfinite(value) else None
        return None


def _scoring(
    experiment: dict[str, Any], metric: str | None, direction: str | None
) -> _Scoring | ToolError:
    objective = experiment.get("spec", {}).get("objective") or {}
    primary = objective.get("objectiveMetricName")
    goal = objective.get("type")
    if not primary or goal not in ("maximize", "minimize"):
        return _invalid("Experiment needs an objective metric and a maximize or minimize direction")
    if metric is None:
        metric = primary
    if metric != primary:
        if metric not in (objective.get("additionalMetricNames") or []):
            return _invalid(f"Metric '{metric}' is not configured for this experiment")
        if direction is None:
            return _invalid("Specify direction='minimize' or 'maximize' for an additional metric")
    # Katib uses the experiment direction to aggregate each metric unless
    # metricStrategies overrides it. Sorting can have a different direction.
    strategy = "max" if goal == "maximize" else "min"
    for rule in objective.get("metricStrategies") or []:
        if rule.get("name") == metric:
            strategy = rule.get("value")
            break
    if strategy not in ("min", "max", "latest"):
        return _invalid(f"Unsupported metric strategy for '{metric}'")
    return _Scoring(metric, direction or goal, strategy)


def _owned_by_experiment(trial: dict[str, Any], uid: str) -> bool:
    """A name label can survive deletion and recreation of the experiment."""
    owners = trial.get("metadata", {}).get("ownerReferences") or []
    return any(
        owner.get("controller") is True
        and owner.get("kind") == "Experiment"
        and owner.get("uid") == uid
        for owner in owners
    )


def _load_trials(
    name: str, namespace: str | None, metric: str | None = None, direction: str | None = None
) -> tuple[str, _Scoring, list[dict[str, Any]]] | ToolError:
    """Resolve the scoring rule before fetching all trials for this experiment."""
    try:
        # Check and use the same namespace even if the kubeconfig default changes.
        ns = namespace if namespace is not None else mcp_utils.get_optimizer_effective_namespace()
        if err := check_optimizer_namespace(ns):
            return err
        experiment = _katib.read_experiment(name, ns)
        scoring = _scoring(experiment, metric, direction)
    except Exception as exc:
        return experiment_error(exc, name)
    if isinstance(scoring, ToolError):
        return scoring
    try:
        trials = _katib.list_trials(name, ns)
    except Exception as exc:
        # A missing Trial API does not mean the Experiment lookup failed.
        if is_request_timeout(exc):
            return experiment_error(exc, name)
        return collection_error(exc)

    uid = experiment.get("metadata", {}).get("uid")
    if not uid or not all(_owned_by_experiment(trial, uid) for trial in trials):
        return ToolError(
            error=f"Cannot verify trial ownership for experiment '{name}' in namespace '{ns}'",
            error_code=ErrorCode.VALIDATION_ERROR,
            hint="Check whether the experiment was recreated and retry with its current trials.",
        )
    return ns, scoring, trials


def rank_trials(
    name: str,
    namespace: str | None = None,
    *,
    metric: str | None = None,
    direction: Literal["maximize", "minimize"] | None = None,
    top_k: StrictInt = 5,
) -> dict[str, Any]:
    """Rank successful trials across the entire experiment before limiting the result.

    Args:
        name: Experiment name.
        namespace: Kubernetes namespace. Defaults to the optimizer namespace.
        metric: Objective metric by default, or a configured additional metric.
        direction: Sort direction. Required for additional metrics.
        top_k: Maximum results to return, capped at 500.

    Returns:
        Resolved namespace, ranked trials, scoring rules, eligible total and exclusion counts.
        Ties retain creation order, then trial name.
    """
    err = validate_k8s_name(name)
    if err:
        return err.model_dump()
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        return _invalid("top_k must be a positive integer").model_dump()
    if direction is not None and direction not in ("maximize", "minimize"):
        return _invalid("direction must be 'maximize' or 'minimize'").model_dump()
    limit = min(top_k, MAX_LIST_LIMIT)
    loaded = _load_trials(name, namespace, metric, direction)
    if isinstance(loaded, ToolError):
        return loaded.model_dump()
    ns, scoring, trials = loaded

    ranked = []
    excluded = {"not_successful": 0, "missing_or_invalid_metric": 0}
    for raw in trials:
        trial = trial_to_dict(raw)
        if trial["status"] != TRIAL_SUCCEEDED:
            excluded["not_successful"] += 1
            continue
        score = scoring.score(trial)
        if score is None:
            excluded["missing_or_invalid_metric"] += 1
            continue
        ranked.append({"name": trial["name"], "score": score, "parameters": trial["parameters"]})

    # list_trials already orders by creation time and name. A stable sort
    # preserves that tie-break even for descending scores.
    ranked.sort(key=lambda row: row["score"], reverse=scoring.direction == "maximize")
    return ToolResponse(
        data={
            "experiment": name,
            "namespace": ns,
            **asdict(scoring),
            "trials": [{"rank": i, **row} for i, row in enumerate(ranked[:limit], 1)],
            "total": len(ranked),
            "excluded": excluded,
        }
    ).model_dump()


def compare_trials(
    name: str,
    trial_names: list[str],
    namespace: str | None = None,
) -> dict[str, Any]:
    """Compare selected trials from one experiment in the requested order.

    Args:
        name: Experiment name.
        trial_names: Two to twenty distinct trial names.
        namespace: Kubernetes namespace. Defaults to the optimizer namespace.

    Returns:
        Resolved namespace, parameters, metrics, status and gap to the best selected
        successful trial. Unscored trials remain visible with a null score and gap.
    """
    err = validate_k8s_name(name)
    if err:
        return err.model_dump()
    if not isinstance(trial_names, list) or not 2 <= len(trial_names) <= _MAX_COMPARISON:
        return _invalid(f"Provide 2 to {_MAX_COMPARISON} trial names").model_dump()
    for trial_name in trial_names:
        if not isinstance(trial_name, str):
            return _invalid("Trial names must be strings").model_dump()
        if err := validate_k8s_name(trial_name, "trial"):
            return err.model_dump()
    requested = set(trial_names)
    if len(requested) != len(trial_names):
        return _invalid("Trial names must be distinct").model_dump()

    loaded = _load_trials(name, namespace)
    if isinstance(loaded, ToolError):
        return loaded.model_dump()
    ns, scoring, trials = loaded

    selected = {}
    for raw in trials:
        trial_name = raw["metadata"]["name"]
        if trial_name in requested:
            selected[trial_name] = trial_to_dict(raw)
    missing = requested.difference(selected)
    if missing:
        return ToolError(
            error=f"Trials not found in experiment '{name}': {', '.join(sorted(missing))}",
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
            hint=f"Use get_hpo_experiment_trials('{name}', namespace='{ns}') to list trials",
        ).model_dump()

    rows = []
    for trial_name in trial_names:
        trial = selected[trial_name]
        score = scoring.score(trial) if trial["status"] == TRIAL_SUCCEEDED else None
        rows.append(
            {
                "name": trial_name,
                "status": trial["status"],
                "score": score,
                "parameters": trial["parameters"],
                "metrics": trial["metrics"],
            }
        )

    choose = max if scoring.direction == "maximize" else min
    best = choose((row["score"] for row in rows if row["score"] is not None), default=None)
    for row in rows:
        score = row["score"]
        gap = abs(best - score) if score is not None else None
        row["gap_to_best"] = gap if gap is not None and math.isfinite(gap) else None
    keys = {key for row in rows for key in row["parameters"]}
    varying = [key for key in sorted(keys) if len({r["parameters"].get(key) for r in rows}) > 1]
    return ToolResponse(
        data={
            "experiment": name,
            "namespace": ns,
            **asdict(scoring),
            "best_trials": [r["name"] for r in rows if best is not None and r["score"] == best],
            "varying_parameters": varying,
            "trials": rows,
        }
    ).model_dump()
