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

"""Serialization helpers for Kubeflow Pipelines SDK types.

The SDK returns ``kfp_server_api`` model objects whose fields include datetimes and
nested models. These helpers read them with ``getattr`` so this module loads without
``kfp`` installed, and return plain, MCP-safe dicts.
"""

import json
from typing import Any

# A run can carry many tasks; the agent needs their states, not an unbounded list.
MAX_TASKS = 50
MAX_CHILD_PODS = 20
MAX_TASK_ARTIFACTS = 20
MAX_PARAMETERS = 50
MAX_PARAMETER_CHARS = 10_000


def _iso(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _state(value: Any) -> str | None:
    # The API reports states upper case (``SUCCEEDED``); the SDK's filters and
    # constants use lower case, so the tools speak lower case throughout.
    if value is None:
        return None
    return str(getattr(value, "value", value)).lower()


def _error_message(obj: Any) -> str | None:
    error = getattr(obj, "error", None)
    return getattr(error, "message", None) or None


def pipeline_to_dict(pipeline: Any) -> dict[str, Any]:
    """Convert a ``V2beta1Pipeline`` into a JSON-safe dict."""
    return {
        "pipeline_id": getattr(pipeline, "pipeline_id", None),
        "name": getattr(pipeline, "display_name", None),
        "description": getattr(pipeline, "description", None),
        "namespace": getattr(pipeline, "namespace", None),
        "created_at": _iso(getattr(pipeline, "created_at", None)),
    }


def pipeline_version_to_dict(version: Any) -> dict[str, Any]:
    """Convert a ``V2beta1PipelineVersion`` into a JSON-safe dict (spec left out)."""
    return {
        "pipeline_version_id": getattr(version, "pipeline_version_id", None),
        "name": getattr(version, "display_name", None),
        "description": getattr(version, "description", None),
        "created_at": _iso(getattr(version, "created_at", None)),
    }


def experiment_to_dict(experiment: Any) -> dict[str, Any]:
    """Convert a ``V2beta1Experiment`` into a JSON-safe dict."""
    return {
        "experiment_id": getattr(experiment, "experiment_id", None),
        "name": getattr(experiment, "display_name", None),
        "description": getattr(experiment, "description", None),
        "namespace": getattr(experiment, "namespace", None),
        "storage_state": _state(getattr(experiment, "storage_state", None)),
        "created_at": _iso(getattr(experiment, "created_at", None)),
        "last_run_created_at": _iso(getattr(experiment, "last_run_created_at", None)),
    }


def _artifact_ids(artifacts: Any) -> tuple[dict[str, list[str]], bool]:
    """Serialize a task's inputs/outputs artifact-ID map within predictable bounds."""
    if not isinstance(artifacts, dict):
        return {}, False
    bounded: dict[str, list[str]] = {}
    truncated = False
    for name, artifact_list in artifacts.items():
        if len(bounded) >= MAX_TASK_ARTIFACTS:
            truncated = True
            break
        raw_ids = (
            artifact_list.get("artifact_ids")
            if isinstance(artifact_list, dict)
            else getattr(artifact_list, "artifact_ids", None)
        )
        ids = (
            [str(aid) for aid in raw_ids if aid is not None]
            if isinstance(raw_ids, (list, tuple))
            else []
        )
        if len(ids) > MAX_TASK_ARTIFACTS:
            ids = ids[:MAX_TASK_ARTIFACTS]
            truncated = True
        bounded[str(name)] = ids
    return bounded, truncated


def _task_to_dict(task: Any) -> dict[str, Any]:
    child_pods = []
    child_pods_truncated = False
    for child in getattr(task, "child_tasks", None) or []:
        pod = getattr(child, "pod_name", None)
        if not pod:
            continue
        if len(child_pods) == MAX_CHILD_PODS:
            child_pods_truncated = True
            break
        child_pods.append(pod)
    inputs, inputs_truncated = _artifact_ids(getattr(task, "inputs", None))
    outputs, outputs_truncated = _artifact_ids(getattr(task, "outputs", None))
    return {
        "task_id": getattr(task, "task_id", None),
        "name": getattr(task, "display_name", None),
        "state": _state(getattr(task, "state", None)),
        "pod_name": getattr(task, "pod_name", None),
        "child_pods": child_pods,
        "child_pods_truncated": child_pods_truncated,
        "error": _error_message(task),
        "execution_id": getattr(task, "execution_id", None) or None,
        "start_time": _iso(getattr(task, "start_time", None)),
        "end_time": _iso(getattr(task, "end_time", None)),
        "inputs": inputs,
        "outputs": outputs,
        "artifacts_truncated": inputs_truncated or outputs_truncated,
    }


def _bounded_parameters(parameters: Any) -> tuple[dict[str, Any], bool]:
    """Keep run parameters within a predictable response budget."""
    parameters = dict(parameters or {})
    bounded: dict[str, Any] = {}
    truncated = len(parameters) > MAX_PARAMETERS
    parameter_chars = 2

    for index, (name, value) in enumerate(parameters.items()):
        if index >= MAX_PARAMETERS:
            truncated = True
            break
        encoded_entry = json.dumps({name: value}, ensure_ascii=False, separators=(",", ":"))
        candidate_chars = parameter_chars + len(encoded_entry) - 2 + (1 if bounded else 0)
        if candidate_chars > MAX_PARAMETER_CHARS:
            truncated = True
            continue
        bounded[name] = value
        parameter_chars = candidate_chars

    return bounded, truncated


def run_to_dict(run: Any, *, include_details: bool = False) -> dict[str, Any]:
    """Convert a ``V2beta1Run`` into a JSON-safe dict.

    The compiled pipeline spec is never included; it can be very large and the agent
    does not need it to follow a run. ``include_details`` adds the run parameters and
    up to ``MAX_TASKS`` task states.
    """
    reference = getattr(run, "pipeline_version_reference", None)
    data: dict[str, Any] = {
        "run_id": getattr(run, "run_id", None),
        "name": getattr(run, "display_name", None),
        "state": _state(getattr(run, "state", None)),
        "experiment_id": getattr(run, "experiment_id", None),
        "pipeline_id": getattr(reference, "pipeline_id", None),
        "pipeline_version_id": getattr(reference, "pipeline_version_id", None),
        "created_at": _iso(getattr(run, "created_at", None)),
        "finished_at": _iso(getattr(run, "finished_at", None)),
        "error": _error_message(run),
    }
    if include_details:
        runtime_config = getattr(run, "runtime_config", None)
        data["parameters"], data["parameters_truncated"] = _bounded_parameters(
            getattr(runtime_config, "parameters", None)
        )
        tasks = getattr(getattr(run, "run_details", None), "task_details", None) or []
        data["tasks"] = [_task_to_dict(task) for task in tasks[:MAX_TASKS]]
        data["tasks_truncated"] = len(tasks) > MAX_TASKS
    return data


def _task_owners_by_child_id(task_details: list[Any]) -> dict[str, set[str]]:
    """Map each child task ID to the display name of its parent task."""
    owners: dict[str, set[str]] = {}
    for task in task_details:
        task_name = getattr(task, "display_name", None)
        if not task_name or task_name == "executor":
            continue
        for child in getattr(task, "child_tasks", None) or []:
            child_id = getattr(child, "task_id", None)
            if child_id:
                owners.setdefault(str(child_id), set()).add(task_name)
    return owners


def run_node_ids(run: Any) -> list[tuple[str | None, str]]:
    """Return ``(task name, argo node id)`` for every node KFP recorded for a run's tasks.

    In KFP v2 / Argo 3.4+, the ``pod_name`` and ``child_tasks[].pod_name`` fields
    contain Argo Workflow Node IDs, not real Kubernetes Pod names. Use
    ``monitoring._resolve_run_pods()`` to map these to actual pods.
    """
    task_details = getattr(getattr(run, "run_details", None), "task_details", None) or []
    task_names_by_id = {
        task_id: getattr(task, "display_name", None)
        for task in task_details
        if (task_id := getattr(task, "task_id", None))
    }
    task_names_by_child_id = _task_owners_by_child_id(task_details)
    task_nodes = [
        (getattr(task, "pod_name", None), getattr(task, "display_name", None))
        for task in task_details
        if getattr(task, "display_name", None) != "executor" and getattr(task, "pod_name", None)
    ]
    pods: list[tuple[str | None, str]] = []
    for task in task_details:
        name = getattr(task, "display_name", None)
        # KFP can report the launcher executor as its own task detail. Attribute it
        # to the user task that owns it so task filters return the user's logs.
        if name == "executor":
            parent_name = task_names_by_id.get(getattr(task, "parent_task_id", None))
            if not parent_name:
                executor_task_id = getattr(task, "task_id", None)
                child_owners = task_names_by_child_id.get(str(executor_task_id), set())
                if len(child_owners) == 1:
                    parent_name = next(iter(child_owners))
            if not parent_name:
                node_id = getattr(task, "pod_name", None)
                matching_parents = [
                    (parent_node, parent_task_name)
                    for parent_node, parent_task_name in task_nodes
                    if node_id and node_id.startswith(f"{parent_node}.")
                ]
                if matching_parents:
                    longest_parent = max(len(parent_node) for parent_node, _ in matching_parents)
                    parent_names = {
                        parent_task_name
                        for parent_node, parent_task_name in matching_parents
                        if len(parent_node) == longest_parent
                    }
                    if len(parent_names) == 1:
                        parent_name = parent_names.pop()
            if parent_name:
                name = parent_name
        pod = getattr(task, "pod_name", None)
        if pod:
            pods.append((name, pod))
        for child in getattr(task, "child_tasks", None) or []:
            child_pod = getattr(child, "pod_name", None)
            if child_pod:
                pods.append((name, child_pod))
    # The same node ID can be listed by a task and as a parent's child.
    return list(dict.fromkeys(pods))


# Backward-compatible alias.
run_pod_names = run_node_ids


__all__ = [
    "MAX_CHILD_PODS",
    "MAX_PARAMETER_CHARS",
    "MAX_PARAMETERS",
    "MAX_TASK_ARTIFACTS",
    "MAX_TASKS",
    "pipeline_to_dict",
    "pipeline_version_to_dict",
    "run_node_ids",
    "run_pod_names",
    "run_to_dict",
]
