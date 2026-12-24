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

"""Discovery tools for training jobs and runtimes."""

import logging
import time
import uuid
from collections import Counter
from typing import Any

from kubeflow.trainer.constants import constants as trainer_constants

from kubeflow_mcp.common.constants import TOOL_PHASES, ErrorCode
from kubeflow_mcp.common.types import (
    ToolError,
    ToolResponse,
    exception_details,
    has_k8s_status,
    is_k8s_forbidden,
    is_k8s_not_found,
)
from kubeflow_mcp.common.utils import (
    K8S_TIMEOUT,
    get_core_v1_api,
    get_custom_objects_api,
    get_trainer_client,
    get_trainer_client_for_namespace,
    get_trainer_effective_namespace,
    get_training_job_status,
)
from kubeflow_mcp.core.policy import (
    apply_policy_filters,
    get_allowed_tools,
    get_effective_persona,
    is_read_only,
)
from kubeflow_mcp.core.security import (
    check_namespace_allowed,
    validate_k8s_name,
    validate_runtime_name,
)
from kubeflow_mcp.trainer.api.pod_diagnostics import get_training_pod_diagnostics

logger = logging.getLogger(__name__)

_TRAINING_TOOLS = set(TOOL_PHASES["training"])
_PACKAGES_POD_TIMEOUT = 60
_PACKAGES_POLL_INTERVAL = 3
# Upper bound on the pip-list log read. A package row is well under 100 bytes,
# so this covers thousands of packages while keeping the read bounded.
_PACKAGES_LOG_LIMIT_BYTES = 1024 * 1024
# Printed by the pod command when the image has no pip.
_PIP_NOT_FOUND = "pip not found"

# Legacy filter/docs used "Succeeded" for finished TrainJobs; API uses "Complete".
_JOB_STATUS_FILTER_ALIASES: dict[str, str] = {
    "Succeeded": "Complete",
}
# The statuses the Trainer SDK reports, taken from its constants so the list cannot
# go stale. There is no "Suspended": a suspended job reports "Created".
_VALID_JOB_STATUSES = frozenset(
    {
        trainer_constants.TRAINJOB_CREATED,
        trainer_constants.TRAINJOB_RUNNING,
        trainer_constants.TRAINJOB_COMPLETE,
        trainer_constants.TRAINJOB_FAILED,
    }
)


def _trainjob_runtime_to_mcp(runtime: object | None) -> dict[str, str] | None:
    """Serialize Runtime object for MCP JSON response."""
    if runtime is None:
        return None
    name = getattr(runtime, "name", None)
    if isinstance(name, str) and name:
        return {"name": name}
    return None


def _trainjob_created_at_to_mcp(job: object) -> str | None:
    """Serialize a TrainJob creation timestamp as an ISO 8601 string."""
    created_at = getattr(job, "creation_timestamp", None)
    if created_at is None:
        return None
    if isinstance(created_at, str):
        return created_at
    isoformat = getattr(created_at, "isoformat", None)
    if callable(isoformat):
        serialized = isoformat()
        if isinstance(serialized, str):
            return serialized
    return None


# Upper bound on steps returned by get_training_job, so a large multi-node job
# cannot blow up the response. The step summary still counts every step.
MAX_JOB_STEPS = 32


def _trainjob_steps_to_mcp(job: object) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a bounded list of a TrainJob's steps and a status summary.

    Steps are the job's pods (initializers and ``node-N``), as reported by the SDK.
    Failed steps come first, then the rest by name, so the cap never hides a failure.
    A step whose pod has no phase yet is reported as ``Unknown``.
    """
    raw_steps = getattr(job, "steps", None)
    steps = sorted(
        raw_steps if isinstance(raw_steps, list) else [],
        key=lambda s: (getattr(s, "status", None) != "Failed", s.name),
    )
    statuses = [getattr(s, "status", None) or "Unknown" for s in steps]
    step_list = [
        {
            "name": step.name,
            "status": status,
            "pod": getattr(step, "pod_name", None),
            "device": getattr(step, "device", None),
            "device_count": getattr(step, "device_count", None),
        }
        for step, status in zip(steps, statuses, strict=True)
    ][:MAX_JOB_STEPS]
    summary = {
        "total": len(steps),
        "by_status": dict(sorted(Counter(statuses).items())),
        "truncated": len(steps) > MAX_JOB_STEPS,
    }
    return step_list, summary


MAX_LIST_LIMIT = 500


def list_training_jobs(
    runtime: str | None = None,
    status: str | None = None,
    namespace: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List training jobs.

    Args:
        runtime: Filter by ClusterTrainingRuntime name (e.g., ``torch-tune``).
        status: Filter by TrainJob status: ``Created``, ``Running``, ``Complete``,
            ``Failed``. ``Succeeded`` is accepted as an alias for ``Complete``.
            Suspended jobs report ``Created``.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.
        limit: Maximum jobs to return. Defaults to 50.

    Returns:
        dict: Response containing:

        - ``jobs`` (list): Matching jobs newest-first by ``created_at`` (jobs without a
          creation time last), each with ``name``, ``status``, ``runtime`` and ``created_at``
        - ``total`` (int): Total matching jobs
        - ``returned`` (int): Number of jobs included in the response
        - ``has_more`` (bool): Whether matching jobs were omitted by ``limit``

    Example:
        >>> list_training_jobs(status="Running")
        {"data": {"jobs": [{"name": "fine-tune-abc", "status": "Running"}], "total": 1}}
    """
    if runtime:
        runtime_err = validate_runtime_name(runtime, "runtime")
        if runtime_err is not None:
            return runtime_err.model_dump()

    normalized_status = None
    if status is not None:
        normalized_status = _JOB_STATUS_FILTER_ALIASES.get(status, status)
        if normalized_status not in _VALID_JOB_STATUSES:
            return ToolError(
                error=f"Unsupported status '{status}'",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={
                    "supported_statuses": sorted(_VALID_JOB_STATUSES),
                    "aliases": dict(_JOB_STATUS_FILTER_ALIASES),
                },
            ).model_dump()

    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        if limit < 1:
            return ToolError(
                error=f"limit must be >= 1, got {limit}",
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()
        limit = min(limit, MAX_LIST_LIMIT)
        client = get_trainer_client_for_namespace(namespace)
        if runtime:
            try:
                rt_obj = client.get_runtime(name=runtime)
            except Exception as e:
                if is_k8s_not_found(e):
                    return ToolError(
                        error=f"TrainingRuntime '{runtime}' not found",
                        error_code=ErrorCode.RESOURCE_NOT_FOUND,
                        hint="Use list_runtimes to find available runtimes",
                        details=exception_details(e),
                    ).model_dump()
                raise
            jobs = client.list_jobs(runtime=rt_obj)
        else:
            jobs = client.list_jobs()

        job_list = []
        for job in jobs:
            jr = job.runtime if hasattr(job, "runtime") else None
            job_data = {
                "name": job.name,
                "status": get_training_job_status(job, namespace),
                "runtime": _trainjob_runtime_to_mcp(jr),
                "created_at": _trainjob_created_at_to_mcp(job),
            }
            job_list.append(job_data)

        if normalized_status is not None:
            job_list = [j for j in job_list if j.get("status") == normalized_status]

        # Kubernetes lists custom objects by name, so without ordering ``limit`` would
        # keep an arbitrary name-ordered page and drop the most recent jobs. Sort
        # newest-first before truncating; jobs without a creation time sort last.
        # (Same reasoning as get_training_events in #439 and health.py log tailing.)
        job_list.sort(
            key=lambda j: (j["created_at"] is not None, j["created_at"] or ""),
            reverse=True,
        )

        truncated_jobs = job_list[:limit]
        return ToolResponse(
            data={
                "jobs": truncated_jobs,
                "total": len(job_list),
                "returned": len(truncated_jobs),
                "has_more": len(job_list) > limit,
            }
        ).model_dump()

    except Exception as e:
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()


def get_training_job(name: str, namespace: str | None = None) -> dict[str, Any]:
    """Get details of a specific training job.

    Args:
        name: The TrainJob name.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.

    Returns:
        dict: Response containing:

        - ``name``, ``status``, ``runtime``, and ``created_at``
          (ISO 8601, or ``null`` when unavailable)
        - ``num_nodes`` (when available)
        - ``steps`` (each step's ``name``, pod ``status``, ``pod``, ``device``,
          and ``device_count``; failed steps first, at most ``MAX_JOB_STEPS``)
        - ``step_summary`` (step counts by status)
        - ``pods`` (readiness, restarts, container failures and scheduling conditions)
          and ``blocking_reasons`` (best-effort, bounded diagnostics).

    Raises:
        ToolError: If job not found (``RESOURCE_NOT_FOUND``).
    """
    name_err = validate_k8s_name(name)
    if name_err is not None:
        return name_err.model_dump()

    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        client = get_trainer_client_for_namespace(namespace)
        job = client.get_job(name=name)

        jr = job.runtime if hasattr(job, "runtime") else None
        status = get_training_job_status(job, namespace)
        steps, step_summary = _trainjob_steps_to_mcp(job)

        next_steps: list[str] = []
        if status == "Failed":
            next_steps = [
                f"get_training_events(name='{name}') — check for OOM/scheduling issues",
                f"get_training_logs(name='{name}') — check error output",
                "Read trainer://guides/troubleshooting",
            ]
        elif status == "Running":
            next_steps = [f"get_training_logs(name='{name}') — check progress"]
        elif status == "Created":
            next_steps = [
                f"get_training_events(name='{name}') — check if scheduling or suspended",
            ]

        # Point at the step that needs attention, which the job status alone hides.
        failed = [s["name"] for s in steps if s["status"] == "Failed"]
        if failed:
            next_steps.insert(
                0, f"get_training_logs(name='{name}', step='{failed[0]}') — failed step"
            )
        elif "Pending" in step_summary["by_status"] and not any(
            hint.startswith("get_training_events") for hint in next_steps
        ):
            next_steps.append(
                f"get_training_events(name='{name}') — pods pending, check scheduling"
            )

        data: dict[str, Any] = {
            "name": job.name,
            "status": status,
            "runtime": _trainjob_runtime_to_mcp(jr),
            "created_at": _trainjob_created_at_to_mcp(job),
            "steps": steps,
            "step_summary": step_summary,
        }
        num_nodes = getattr(job, "num_nodes", None)
        if isinstance(num_nodes, int):
            data["num_nodes"] = num_nodes
        if next_steps:
            data["next_steps"] = next_steps
        data.update(get_training_pod_diagnostics(name, namespace))

        return ToolResponse(data=data).model_dump()

    except Exception as e:
        if is_k8s_not_found(e):
            return ToolError(
                error=f"Training job '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()


def list_runtimes() -> dict[str, Any]:
    """List available TrainingRuntimes and ClusterTrainingRuntimes.

    Call this if ``fine_tune()`` fails with "runtime not found" to see
    what runtimes are installed in the cluster.

    Returns:
        dict: Response containing:

        - ``runtimes`` (list): Available runtimes with ``name``
        - ``total`` (int): Runtime count

    Example:
        >>> list_runtimes()
        {"data": {"runtimes": [{"name": "torch-tune"}, {"name": "torch-distributed"}], "total": 2}}
    """
    try:
        client = get_trainer_client()
        runtimes = client.list_runtimes()

        runtime_list = []
        for rt in runtimes:
            runtime_list.append(
                {
                    "name": rt.name if hasattr(rt, "name") else str(rt),
                }
            )

        return ToolResponse(
            data={"runtimes": runtime_list, "total": len(runtime_list)}
        ).model_dump()

    except Exception as e:
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()


def _get_runtime_image(name: str, runtime_obj: Any = None) -> str | None:
    """Extract container image from an SDK Runtime or ClusterTrainingRuntime CRD."""
    if runtime_obj is not None:
        trainer = getattr(runtime_obj, "trainer", None)
        image = getattr(trainer, "image", None) if trainer is not None else None
        if image:
            return str(image)
    else:
        try:
            client = get_trainer_client()
            rt = client.get_runtime(name=name)
            trainer = getattr(rt, "trainer", None)
            image = getattr(trainer, "image", None) if trainer is not None else None
            if image:
                return str(image)
        except Exception:
            pass

    try:
        api = get_custom_objects_api()
        rt = api.get_cluster_custom_object(
            group="trainer.kubeflow.org",
            version="v1alpha1",
            plural="clustertrainingruntimes",
            name=name,
        )
        for rj in rt.get("spec", {}).get("template", {}).get("spec", {}).get("replicatedJobs", []):
            containers = (
                rj.get("template", {})
                .get("spec", {})
                .get("template", {})
                .get("spec", {})
                .get("containers", [])
            )
            for c in containers:
                img = c.get("image")
                if img:
                    return str(img)
    except Exception:
        pass
    return None


def _can_create_pods() -> bool:
    """get_runtime is read-only, but include_packages creates a Pod.

    Only allow it when the persona and policy still expose a training tool and read_only is off.
    """
    if is_read_only():
        return False
    tools = get_allowed_tools(get_effective_persona())
    if tools is None:
        tools = _TRAINING_TOOLS
    return bool(apply_policy_filters(set(tools)) & _TRAINING_TOOLS)


def _pod_error_message(action: str, pod_name: str, exc: Exception) -> str:
    """Format a packages_error message for failures on the temporary pip-list pod."""
    if is_k8s_not_found(exc):
        return (
            f"Temporary pip-list pod '{pod_name}' was deleted or evicted before {action} completed"
        )
    if is_k8s_forbidden(exc):
        return f"Permission denied while {action} for pip-list pod '{pod_name}': {exc}"
    return f"Failed while {action} for pip-list pod '{pod_name}': {exc}"


def _cleanup_pip_list_pod(core: Any, pod_name: str, namespace: str) -> None:
    """Best-effort deletion of a temporary pip-list pod (ignoring 404s)."""
    try:
        core.delete_namespaced_pod(
            name=pod_name,
            namespace=namespace,
            grace_period_seconds=0,
            _request_timeout=K8S_TIMEOUT,
        )
    except Exception as e:
        if not is_k8s_not_found(e):
            logger.warning("Failed to delete pip-list pod %s/%s", namespace, pod_name)


def _is_transient_poll_error(exc: Exception) -> bool:
    """Return True for transient apiserver/transport errors worth retrying until deadline."""
    if has_k8s_status(exc, 429, 500, 502, 503, 504):
        return True
    from urllib3.exceptions import TimeoutError as Urllib3Timeout

    return any(
        isinstance(c, (TimeoutError, ConnectionError, Urllib3Timeout))
        for c in (exc, exc.__cause__, exc.__context__)
        if c is not None
    )


def _poll_pip_list_pod(
    core: Any, pod_name: str, namespace: str
) -> tuple[str | None, dict[str, Any] | None]:
    """Poll the pip-list pod until it terminates, times out, or fails permanently."""
    deadline = time.monotonic() + _PACKAGES_POD_TIMEOUT
    phase: str | None = None
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            pod = core.read_namespaced_pod(name=pod_name, namespace=namespace)
            last_error = None
            phase = getattr(getattr(pod, "status", None), "phase", None)
            if phase in ("Succeeded", "Failed"):
                return phase, None
        except Exception as e:
            logger.warning(
                "Failed polling pip-list pod %s/%s: %s", namespace, pod_name, e, exc_info=True
            )
            if not _is_transient_poll_error(e):
                return None, {"packages_error": _pod_error_message("polling status", pod_name, e)}
            last_error = e
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(_PACKAGES_POLL_INTERVAL, remaining))

    if last_error is not None:
        return None, {"packages_error": _pod_error_message("polling status", pod_name, last_error)}
    return phase, {
        "packages_error": (
            f"Pod '{pod_name}' did not complete within {_PACKAGES_POD_TIMEOUT}s (phase: {phase})"
        )
    }


def _parse_pip_list_output(logs: str | None, pod_name: str) -> dict[str, Any]:
    """Parse ``pip list`` output from a completed pip-list pod."""
    if not logs or not logs.strip():
        return {"packages_error": f"pip-list pod '{pod_name}' returned no log output"}

    if logs.rstrip().endswith(_PIP_NOT_FOUND):
        return {"packages_error": "pip is not installed in the runtime image"}

    packages = []
    for line in logs.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] != "Package" and parts[0].strip("-"):
            packages.append({"name": parts[0], "version": parts[1]})
    return {"packages": packages, "total": len(packages)}


def _fetch_packages_via_pod(runtime_name: str, runtime_obj: Any = None) -> dict[str, Any]:
    """Create a lightweight Pod to run ``pip list`` using the runtime's image.

    Creates a temporary Pod from the runtime's container image to list packages.
    Avoids creating a full TrainJob whose entrypoint would crash without a script.

    The pod includes emptyDir volumes for writable directories so it works
    on platforms with read-only root filesystems.
    """
    if not _can_create_pods():
        return {
            "packages_error": "Listing packages creates a Pod, which this persona/policy "
            "does not allow (needs a training persona and no read_only policy)"
        }

    image = _get_runtime_image(runtime_name, runtime_obj=runtime_obj)
    if not image:
        return {
            "packages_error": f"Could not extract container image from runtime '{runtime_name}'"
        }

    try:
        ns = get_trainer_effective_namespace()
    except Exception as e:
        logger.warning("Could not resolve namespace for pip-list pod: %s", e, exc_info=True)
        return {"packages_error": f"Could not resolve namespace for pip-list pod: {e}"}

    ns_err = check_namespace_allowed(ns)
    if ns_err is not None:
        return {"packages_error": f"Namespace '{ns}' not allowed by policy"}

    pod_name = f"mcp-pip-list-{uuid.uuid4().hex[:8]}"
    pod_manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": ns,
            "labels": {"app.kubernetes.io/managed-by": "kubeflow-mcp", "purpose": "pip-list"},
        },
        "spec": {
            "restartPolicy": "Never",
            "volumes": [
                {"name": "tmp", "emptyDir": {}},
                {"name": "workspace", "emptyDir": {}},
                {"name": "dot-local", "emptyDir": {}},
                {"name": "dot-cache", "emptyDir": {}},
            ],
            "containers": [
                {
                    "name": "pip-list",
                    "image": image,
                    "command": [
                        "sh",
                        "-c",
                        "pip list --format=columns 2>/dev/null || pip list 2>/dev/null"
                        f" || echo '{_PIP_NOT_FOUND}'",
                    ],
                    "resources": {
                        "requests": {"cpu": "100m", "memory": "128Mi"},
                        "limits": {"cpu": "500m", "memory": "256Mi"},
                    },
                    "volumeMounts": [
                        {"name": "tmp", "mountPath": "/tmp"},
                        {"name": "workspace", "mountPath": "/workspace"},
                        {"name": "dot-local", "mountPath": "/.local"},
                        {"name": "dot-cache", "mountPath": "/.cache"},
                    ],
                }
            ],
        },
    }

    core: Any = None
    needs_cleanup = False
    try:
        try:
            core = get_core_v1_api()
            core.create_namespaced_pod(namespace=ns, body=pod_manifest)
            needs_cleanup = True
        except Exception as e:
            logger.warning(
                "Failed to create pip-list pod %s/%s: %s", ns, pod_name, e, exc_info=True
            )
            if core is not None and not has_k8s_status(e, 400, 401, 403, 404, 409, 422):
                needs_cleanup = True
            return {"packages_error": f"Failed to create pip-list pod: {e}"}

        phase, poll_err = _poll_pip_list_pod(core, pod_name, ns)
        if poll_err is not None:
            return poll_err

        # Read full log to avoid dropping header/first packages with tail_lines
        try:
            logs = core.read_namespaced_pod_log(
                name=pod_name, namespace=ns, limit_bytes=_PACKAGES_LOG_LIMIT_BYTES
            )
        except Exception as e:
            logger.warning(
                "Failed reading logs from pip-list pod %s/%s: %s", ns, pod_name, e, exc_info=True
            )
            msg = _pod_error_message("reading logs", pod_name, e)
            if phase == "Failed":
                return {"packages_error": f"pip-list pod failed ({msg})"}
            return {"packages_error": msg}

        if phase == "Failed":
            return {
                "packages_error": "pip-list pod failed",
                "logs": logs[-500:] if logs else "no logs",
            }

        return _parse_pip_list_output(logs, pod_name)

    finally:
        if core is not None and needs_cleanup:
            _cleanup_pip_list_pod(core, pod_name, ns)


def _extract_runtime_metadata(rt: Any) -> dict[str, Any]:
    """Extract runtime details from SDK Runtime object or CRD spec."""
    rt_name = rt.name if hasattr(rt, "name") else str(rt)
    data: dict[str, Any] = {"name": rt_name}

    trainer = getattr(rt, "trainer", None)
    if trainer is not None:
        framework = getattr(trainer, "framework", None)
        if framework:
            data["framework"] = framework
        image = getattr(trainer, "image", None)
        if image:
            data["image"] = str(image)
        num_nodes = getattr(trainer, "num_nodes", None)
        if num_nodes is not None:
            data["num_nodes"] = num_nodes
        device = getattr(trainer, "device", None)
        if device and device != "UNKNOWN":
            data["device"] = device
        device_count = getattr(trainer, "device_count", None)
        if device_count and device_count != "UNKNOWN":
            data["device_count"] = device_count
        tt = getattr(trainer, "trainer_type", None)
        if tt is not None:
            data["trainer_type"] = getattr(tt, "value", str(tt))

    pretrained_model = getattr(rt, "pretrained_model", None)
    if pretrained_model:
        data["pretrained_model"] = pretrained_model

    spec = getattr(rt, "spec", None)
    if spec is not None:
        ml_policy = getattr(spec, "ml_policy", None)
        if "framework" not in data:
            framework = getattr(ml_policy, "torch", None) or getattr(ml_policy, "mpi", None)
            if framework:
                data["framework"] = framework
        template = getattr(spec, "template", None)
        if template is not None:
            replicated_jobs = getattr(getattr(template, "spec", None), "replicated_jobs", None)
            if replicated_jobs:
                data["replicated_jobs"] = [
                    {
                        "name": getattr(rj, "name", None),
                        "replicas": getattr(
                            getattr(getattr(rj, "template", None), "spec", None),
                            "completions",
                            None,
                        ),
                    }
                    for rj in replicated_jobs
                ]

    return data


def get_runtime(name: str, include_packages: bool = False) -> dict[str, Any]:
    """Get TrainingRuntime or ClusterTrainingRuntime configuration.

    Args:
        name: Runtime name (e.g., ``torch-distributed``).
        include_packages: If True, fetches pip packages by creating a
            temporary Pod (slow, ~30-60s).  Default False.

    Returns:
        dict: Response containing runtime ``name``, configuration, and
        optionally ``packages`` list.

    Raises:
        ToolError: If runtime not found (``RESOURCE_NOT_FOUND``).
    """
    name_err = validate_runtime_name(name)
    if name_err is not None:
        return name_err.model_dump()

    try:
        client = get_trainer_client()
        rt = client.get_runtime(name=name)
        data = _extract_runtime_metadata(rt)

        if include_packages:
            data.update(_fetch_packages_via_pod(name, runtime_obj=rt))

        return ToolResponse(data=data).model_dump()

    except Exception as e:
        if is_k8s_not_found(e):
            return ToolError(
                error=f"Runtime '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            details=exception_details(e),
        ).model_dump()
