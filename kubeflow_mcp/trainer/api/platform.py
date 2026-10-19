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

"""Platform administration tools for CRD inspection, runtime management, and controller debugging.

These tools are primarily intended for the platform-admin persona but
inspect_crd/inspect_controller are also available to ml-engineer.
"""

import logging
from typing import Any

from kubeflow.trainer.constants import constants as trainer_constants

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import (
    ToolError,
    ToolResponse,
    exception_details,
    is_k8s_forbidden,
    is_k8s_not_found,
    k8s_conflict_reason,
)
from kubeflow_mcp.core.security import (
    check_namespace_allowed,
    validate_namespace,
    validate_runtime_name,
)
from kubeflow_mcp.trainer.constants import TRAINER_CONTROLLER_LABEL_SELECTORS

logger = logging.getLogger(__name__)

_TRAINER_CRD_GROUP = "trainer.kubeflow.org"
_MAX_TAIL_LINES = 1000
_LOG_TAIL_DEFAULT = 200


_DEFAULT_CONTROLLER_NAMESPACES = ["kubeflow", "kubeflow-system"]

_PATCH_ALLOWED_KEYS = frozenset({"spec", "metadata"})
_CLUSTER_RUNTIME_KIND = "ClusterTrainingRuntime"
_SPEC_ALLOWED_KEYS = frozenset({"template", "labels", "annotations"})


def _get_controller_namespace() -> str | None:
    """Get controller namespace from env/config override, or None for auto-scan."""
    import os

    ns = os.getenv("KUBEFLOW_MCP_CONTROLLER_NAMESPACE")
    if ns:
        return ns
    try:
        from kubeflow_mcp.core.config import load_config

        cfg = load_config()
        if cfg.trainer.controller_namespace:
            return cfg.trainer.controller_namespace
    except Exception:
        pass
    return None


def _find_controller_pod(namespace: str | None = None):
    """Find controller pod by label selectors.

    Resolution order:
    1. Explicit ``namespace`` arg (from tool call)
    2. KUBEFLOW_MCP_CONTROLLER_NAMESPACE env var / config file
    3. Scan default namespaces: kubeflow, kubeflow-system

    If no pod is found and any lookup failed, the last error is raised instead of
    reporting the pod as missing: a failed search is not evidence of absence.
    """
    core = mcp_utils.get_core_v1_api()
    configured_ns = namespace or _get_controller_namespace()
    namespaces = [configured_ns] if configured_ns else _DEFAULT_CONTROLLER_NAMESPACES

    last_error: Exception | None = None
    for ns in namespaces:
        for label in TRAINER_CONTROLLER_LABEL_SELECTORS:
            try:
                pods = core.list_namespaced_pod(
                    namespace=ns,
                    label_selector=label,
                    _request_timeout=mcp_utils.K8S_TIMEOUT,
                )
                if pods.items:
                    return pods.items[0], ns, core
            except Exception as e:
                last_error = e

    if last_error is not None:
        raise last_error

    searched = configured_ns or ", ".join(_DEFAULT_CONTROLLER_NAMESPACES)
    return None, searched, core


def inspect_crd(name: str | None = None) -> dict[str, Any]:
    """List Trainer CRDs or get details for a specific one.

    Args:
        name: Full CRD name (e.g. ``trainjobs.trainer.kubeflow.org``).
            Omit to list all Trainer CRDs in the ``trainer.kubeflow.org`` group.

    Returns:
        dict: If name omitted: ``crds`` list with name, group, versions, scope.
            If name given: CRD metadata, versions, validation schema, conditions.
    """
    try:
        api = mcp_utils.get_apiextensions_api()

        if name is None:
            all_crds = api.list_custom_resource_definition(
                _request_timeout=mcp_utils.K8S_TIMEOUT,
            )
            trainer_crds = []
            for crd in all_crds.items:
                if crd.spec.group == _TRAINER_CRD_GROUP:
                    trainer_crds.append(
                        {
                            "name": crd.metadata.name,
                            "group": crd.spec.group,
                            "versions": [v.name for v in crd.spec.versions],
                            "scope": crd.spec.scope,
                            "served_versions": [v.name for v in crd.spec.versions if v.served],
                        }
                    )
            return ToolResponse(
                data={"crds": trainer_crds, "count": len(trainer_crds)}
            ).model_dump()

        crd = api.read_custom_resource_definition(
            name=name,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )

        versions = []
        for v in crd.spec.versions:
            version_info: dict[str, Any] = {
                "name": v.name,
                "served": v.served,
                "storage": v.storage,
            }
            if v.schema and v.schema.open_apiv3_schema:
                props = v.schema.open_apiv3_schema.properties or {}
                if "spec" in props and props["spec"].properties:
                    version_info["spec_fields"] = list(props["spec"].properties.keys())
            versions.append(version_info)

        return ToolResponse(
            data={
                "name": crd.metadata.name,
                "group": crd.spec.group,
                "scope": crd.spec.scope,
                "versions": versions,
                "conditions": [
                    {"type": c.type, "status": c.status} for c in (crd.status.conditions or [])
                ],
            }
        ).model_dump()

    except Exception as e:
        logger.warning("inspect_crd(%s) failed: %s", name, e, exc_info=True)
        if is_k8s_not_found(e):
            return ToolError(
                error=f"CRD '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED
            if is_k8s_forbidden(e)
            else ErrorCode.KUBERNETES_ERROR,
            details=exception_details(e),
        ).model_dump()


def inspect_controller(
    view: str = "logs",
    namespace: str | None = None,
    tail_lines: int = _LOG_TAIL_DEFAULT,
) -> dict[str, Any]:
    """Inspect the trainer-controller-manager pod.

    Args:
        view: ``"logs"`` for pod logs, ``"events"`` for K8s events.
        namespace: Controller namespace. Omit to auto-discover
            (scans kubeflow, kubeflow-system by default). An explicit
            namespace must be allowed by the namespace policy.
        tail_lines: Log lines to return (only for view="logs"). Default 200.

    Returns:
        dict: If view="logs": ``pod``, ``namespace``, ``logs``, ``tail_lines``.
            If view="events": ``pod``, ``namespace``, ``events`` list.
    """
    if namespace is not None:
        namespace_err = validate_namespace(namespace)
        if namespace_err is not None:
            return namespace_err.model_dump()
        # Only a caller-supplied namespace is policy-checked. Auto-discovery targets
        # the admin-configured controller namespace, which the caller cannot steer,
        # and check_namespace_allowed(None) would resolve the TrainJob default
        # namespace instead of where the controller runs.
        policy_err = check_namespace_allowed(namespace)
        if policy_err is not None:
            return policy_err.model_dump()

    valid_views = ("logs", "events")
    if view not in valid_views:
        return ToolError(
            error=f"Invalid view '{view}'. Must be one of: {valid_views}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    if tail_lines < 1:
        return ToolError(
            error=f"tail_lines must be >= 1, got {tail_lines}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()
    tail_lines = min(tail_lines, _MAX_TAIL_LINES)

    try:
        pod, searched_ns, core = _find_controller_pod(namespace)

        if not pod:
            return ToolError(
                error=f"No controller pod found in namespace '{searched_ns}'",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
                details={
                    "searched_namespace": searched_ns,
                    "hint": (
                        "Set KUBEFLOW_MCP_CONTROLLER_NAMESPACE env var or pass "
                        "namespace= to override"
                    ),
                },
            ).model_dump()

        pod_name = pod.metadata.name
        pod_ns = pod.metadata.namespace

        if view == "logs":
            logs = core.read_namespaced_pod_log(
                name=pod_name,
                namespace=pod_ns,
                tail_lines=tail_lines,
                _request_timeout=mcp_utils.K8S_TIMEOUT,
            )
            return ToolResponse(
                data={
                    "pod": pod_name,
                    "namespace": pod_ns,
                    "logs": logs,
                    "tail_lines": tail_lines,
                    "phase": pod.status.phase,
                }
            ).model_dump()

        events = core.list_namespaced_event(
            namespace=pod_ns,
            field_selector=f"involvedObject.name={pod_name}",
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )
        event_list = [
            {
                "type": ev.type,
                "reason": ev.reason,
                "message": ev.message,
                "count": ev.count,
                "first_seen": ev.first_timestamp.isoformat() if ev.first_timestamp else None,
                "last_seen": ev.last_timestamp.isoformat() if ev.last_timestamp else None,
            }
            for ev in events.items
        ]
        return ToolResponse(
            data={
                "pod": pod_name,
                "namespace": pod_ns,
                "events": event_list,
                "count": len(event_list),
            }
        ).model_dump()

    except Exception as e:
        logger.warning("inspect_controller(%s, %s) failed: %s", view, namespace, e, exc_info=True)
        if is_k8s_forbidden(e):
            return ToolError(
                error=f"Permission denied while looking up the controller pod: {e}",
                error_code=ErrorCode.PERMISSION_DENIED,
                details={
                    **exception_details(e),
                    "hint": "Grant the server's service account list access to pods "
                    "in the controller namespace",
                },
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.KUBERNETES_ERROR,
            details=exception_details(e),
        ).model_dump()


# Merged list key -> field that identifies an entry (a volume can be mounted at several paths).
_MERGED_LIST_KEYS = {
    "replicatedJobs": "name",
    "containers": "name",
    "initContainers": "name",
    "env": "name",
    "volumes": "name",
    "volumeMounts": "mountPath",
}


_MERGE_SEMANTICS = (
    "Keyed lists (replicatedJobs, containers, initContainers, env, volumes by name; "
    "volumeMounts by mountPath) merge by key: unmentioned entries are kept and a partial list cannot "
    "remove one. Listing every current entry applies the supplied order. An empty list [] "
    "replaces the list and clears all entries. Other lists are replaced; null deletes a key."
)


def _is_keyed_list(value: Any, id_field: str) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(i, dict) and id_field in i for i in value)
    )


def _merge(current: Any, patch: Any, key: str | None = None) -> Any:
    """Overlay ``patch`` on ``current``, merging name-keyed lists entry by entry."""
    if isinstance(patch, dict) and isinstance(current, dict):
        merged = dict(current)
        for k, value in patch.items():
            if value is None:
                merged.pop(k, None)
            else:
                merged[k] = _merge(current.get(k), value, k)
        return merged
    id_field = _MERGED_LIST_KEYS.get(key)
    if id_field and _is_keyed_list(patch, id_field) and _is_keyed_list(current, id_field):
        patch_by_id = {item[id_field]: item for item in patch}
        current_by_id = {c[id_field]: c for c in current}
        if current_by_id.keys() <= patch_by_id.keys():
            # Every current entry is listed: honour the supplied order (initContainers run in sequence).
            return [_merge(current_by_id.get(p[id_field], {}), p) for p in patch]
        merged_list = [_merge(c, patch_by_id.pop(c[id_field], {})) for c in current]
        return merged_list + list(patch_by_id.values())
    return patch


def _expand_named_lists(current: Any, patch: Any, key: str | None = None) -> Any:
    """Keep the shape of ``patch`` but carry the sibling entries of its name-keyed lists.

    The API server applies a ClusterTrainingRuntime patch as a JSON merge patch
    (RFC 7386), which replaces a list wholesale. Sending a patch that names one
    replicated job or container as-is would delete every other entry.
    """
    if isinstance(patch, dict):
        cur = current if isinstance(current, dict) else {}
        return {k: _expand_named_lists(cur.get(k), v, k) for k, v in patch.items()}
    id_field = _MERGED_LIST_KEYS.get(key)
    if id_field and _is_keyed_list(patch, id_field) and _is_keyed_list(current, id_field):
        return _merge(current, patch, key)
    return patch


def _current_runtime_resource_version(name: str) -> str | None:
    """Best-effort read of a runtime's resourceVersion for the patch preview."""
    try:
        api = mcp_utils.get_custom_objects_api()
        runtime = api.get_cluster_custom_object(
            group=trainer_constants.GROUP,
            version=trainer_constants.VERSION,
            plural="clustertrainingruntimes",
            name=name,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )
        return runtime.get("metadata", {}).get("resourceVersion")
    except Exception:
        # The preview stays usable without it; the confirmed call reports real errors.
        logger.debug("Could not read resourceVersion for %s", name, exc_info=True)
        return None


def patch_runtime(
    name: str,
    patch: dict[str, Any] | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """JSON merge patch on a ClusterTrainingRuntime.

    Use to update images, add volumes, change defaults without full replacement.
    Lists under these keys whose entries all carry their key (``name`` for
    ``replicatedJobs``, ``containers``, ``initContainers``, ``env``, ``volumes``;
    ``mountPath`` for ``volumeMounts``) are merged by that key: entries the patch does not mention are kept, so removing one entry
    is not possible here. If the patch lists every current entry, its order is applied
    (reordering); otherwise current order is kept and new entries are appended. An empty
    list (``[]``) is not merged: it replaces the list and clears every entry. Other
    lists are replaced. The patch is rejected with a conflict if the runtime changes
    between the read and the write; re-run it to retry. Pass ``metadata.resourceVersion``
    (from the preview) to also reject changes made since that version. Top-level keys are restricted to ``spec`` and ``metadata``;
    deep structure is validated by the K8s API. Intended for platform-admin
    persona only.

    The preview reads the runtime from the cluster API to return its current
    ``resource_version`` (it is not offline). Put that value in the patch as
    ``metadata.resourceVersion`` to make the patch fail with ``CONFLICT``
    instead of overwriting a change made by someone else in the meantime.

    Args:
        name: ClusterTrainingRuntime name.
        patch: Merge patch dict. Allowed top-level keys: spec, metadata.
        confirmed: Must be True to apply. False returns a preview.

    Returns:
        dict: Preview or applied patch result.
    """
    name_err = validate_runtime_name(name)
    if name_err is not None:
        return name_err.model_dump()

    if not patch:
        return ToolError(
            error="patch parameter is required",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    bad_keys = set(patch.keys()) - _PATCH_ALLOWED_KEYS
    if bad_keys:
        return ToolError(
            error=f"Invalid top-level patch keys: {sorted(bad_keys)}. "
            f"Allowed: {sorted(_PATCH_ALLOWED_KEYS)}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    if not confirmed:
        preview: dict[str, Any] = {
            "action": "preview",
            "runtime": name,
            "patch": patch,
            "message": "Set confirmed=True to apply this patch.",
            "merge_semantics": _MERGE_SEMANTICS,
        }
        metadata = patch.get("metadata")
        supplied_rv = metadata.get("resourceVersion") if isinstance(metadata, dict) else None
        resource_version = _current_runtime_resource_version(name)
        if resource_version:
            preview["resource_version"] = resource_version
            if supplied_rv and supplied_rv != resource_version:
                preview["hint"] = (
                    f'Patch metadata.resourceVersion "{supplied_rv}" is stale '
                    f'(current is "{resource_version}"). Inspect the latest runtime and '
                    f'update "metadata": {{"resourceVersion": "{resource_version}"}} '
                    "before confirming."
                )
            elif not supplied_rv:
                preview["hint"] = (
                    "To avoid overwriting a concurrent change, add "
                    f'"metadata": {{"resourceVersion": "{resource_version}"}} to the patch.'
                )
        else:
            preview["hint"] = (
                "Could not read the runtime's current resourceVersion; verify the runtime "
                "exists and you have read access before confirming."
            )
        return ToolResponse(data=preview).model_dump()

    try:
        api = mcp_utils.get_custom_objects_api()
        current = api.get_cluster_custom_object(
            group=trainer_constants.GROUP,
            version=trainer_constants.VERSION,
            plural="clustertrainingruntimes",
            name=name,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )
        body = _expand_named_lists(current, patch)
        resource_version = current.get("metadata", {}).get("resourceVersion")
        if resource_version:
            # 409 if the runtime changed since the read above; a caller-supplied version is kept
            # so a change since the caller's own read is rejected too.
            body.setdefault("metadata", {}).setdefault("resourceVersion", resource_version)
        result = api.patch_cluster_custom_object(
            group=trainer_constants.GROUP,
            version=trainer_constants.VERSION,
            plural="clustertrainingruntimes",
            name=name,
            body=body,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )

        return ToolResponse(
            data={
                "runtime": name,
                "patched": True,
                "message": f"ClusterTrainingRuntime '{name}' patched successfully",
                "resource_version": result.get("metadata", {}).get("resourceVersion"),
            }
        ).model_dump()

    except Exception as e:
        logger.warning("patch_runtime(%s) failed: %s", name, e, exc_info=True)
        if is_k8s_not_found(e):
            return ToolError(
                error=f"ClusterTrainingRuntime '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        if k8s_conflict_reason(e):
            return ToolError(
                error=f"ClusterTrainingRuntime '{name}' changed since it was read",
                error_code=ErrorCode.CONFLICT,
                details=exception_details(e),
                hint=(
                    "Call patch_runtime with confirmed=False to get the current "
                    "resource_version, check the latest spec, then retry with that "
                    "metadata.resourceVersion."
                ),
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED
            if is_k8s_forbidden(e)
            else ErrorCode.KUBERNETES_ERROR,
            details=exception_details(e),
        ).model_dump()


def create_runtime(
    name: str,
    spec: dict[str, Any] | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Create a new ClusterTrainingRuntime.

    Top-level spec keys are restricted to ``template``, ``labels``, and
    ``annotations``; deep structure is validated by the K8s API.
    Intended for platform-admin persona only.

    Args:
        name: Name for the new runtime.
        spec: Spec dict. Allowed top-level keys: template, labels, annotations.
        confirmed: Must be True to create. False returns a preview.

    Returns:
        dict: Preview or creation result.
    """
    name_err = validate_runtime_name(name)
    if name_err is not None:
        return name_err.model_dump()

    if not spec:
        return ToolError(
            error="spec parameter is required",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    bad_keys = set(spec.keys()) - _SPEC_ALLOWED_KEYS
    if bad_keys:
        return ToolError(
            error=f"Invalid top-level spec keys: {sorted(bad_keys)}. "
            f"Allowed: {sorted(_SPEC_ALLOWED_KEYS)}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    body = {
        "apiVersion": f"{trainer_constants.GROUP}/{trainer_constants.VERSION}",
        "kind": "ClusterTrainingRuntime",
        "metadata": {"name": name},
        "spec": spec,
    }

    if not confirmed:
        return ToolResponse(
            data={
                "action": "preview",
                "runtime": name,
                "body": body,
                "message": "Set confirmed=True to create this runtime.",
            }
        ).model_dump()

    try:
        api = mcp_utils.get_custom_objects_api()
        result = api.create_cluster_custom_object(
            group=trainer_constants.GROUP,
            version=trainer_constants.VERSION,
            plural="clustertrainingruntimes",
            body=body,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )

        return ToolResponse(
            data={
                "runtime": name,
                "created": True,
                "message": f"ClusterTrainingRuntime '{name}' created successfully",
                "resource_version": result.get("metadata", {}).get("resourceVersion"),
            }
        ).model_dump()

    except Exception as e:
        logger.warning("create_runtime(%s) failed: %s", name, e, exc_info=True)
        if k8s_conflict_reason(e):
            return ToolError(
                error=f"ClusterTrainingRuntime '{name}' already exists",
                error_code=ErrorCode.CONFLICT,
                details=exception_details(e),
                hint="Use patch_runtime to change it, or create it under another name.",
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED
            if is_k8s_forbidden(e)
            else ErrorCode.KUBERNETES_ERROR,
            details=exception_details(e),
        ).model_dump()


def _uses_cluster_runtime(job: dict[str, Any], name: str) -> bool:
    """Whether a TrainJob's runtimeRef points at the ClusterTrainingRuntime ``name``.

    ``kind`` and ``apiGroup`` are optional in a runtimeRef and default to
    ClusterTrainingRuntime and the Trainer group, so a bare ``{"name": ...}``
    still counts. A namespaced TrainingRuntime with the same name does not.
    """
    ref = (job.get("spec") or {}).get("runtimeRef") or {}
    return (
        ref.get("name") == name
        and (ref.get("kind") or _CLUSTER_RUNTIME_KIND) == _CLUSTER_RUNTIME_KIND
        and (ref.get("apiGroup") or trainer_constants.GROUP) == trainer_constants.GROUP
    )


def delete_runtime(
    name: str,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Delete a ClusterTrainingRuntime.

    Lists dependent TrainJobs as a warning before deletion.

    Args:
        name: ClusterTrainingRuntime name to delete.
        confirmed: Must be True to delete. False returns a preview with dependents.

    Returns:
        dict: Preview with dependent jobs, or deletion result. The preview carries
        ``dependents_checked``; when it is False the TrainJob listing failed, so an
        empty ``dependent_jobs`` and a zero count do not mean nothing depends on
        the runtime. A confirmed delete returns an error instead of deleting when
        the listing fails.
    """
    name_err = validate_runtime_name(name)
    if name_err is not None:
        return name_err.model_dump()

    try:
        api = mcp_utils.get_custom_objects_api()

        dependent_jobs = []
        check_exc: Exception | None = None
        try:
            jobs = api.list_cluster_custom_object(
                group=trainer_constants.GROUP,
                version=trainer_constants.VERSION,
                plural=trainer_constants.TRAINJOB_PLURAL,
                _request_timeout=mcp_utils.K8S_TIMEOUT,
            )
            for job in jobs.get("items", []):
                if _uses_cluster_runtime(job, name):
                    dependent_jobs.append(
                        {
                            "name": job["metadata"]["name"],
                            "namespace": job["metadata"].get("namespace", "unknown"),
                        }
                    )
        except Exception as e:
            check_exc = e
            logger.warning("Could not list TrainJobs that use runtime %s: %s", name, e)

        # An empty list only means "no dependents" if the listing worked, so the
        # preview says whether it did.
        checked = check_exc is None

        if not confirmed:
            message = "Set confirmed=True to delete this runtime."
            if not checked:
                warning = (
                    "Could not check which TrainJobs use this runtime, so any that do "
                    "would fail if it were deleted."
                )
                message = "A confirmed delete is refused until the TrainJob listing works."
            elif dependent_jobs:
                warning = (
                    f"{len(dependent_jobs)} TrainJob(s) reference this runtime. "
                    "They will fail if the runtime is deleted."
                )
            else:
                warning = "No dependent TrainJobs found."
            data: dict[str, Any] = {
                "action": "preview",
                "runtime": name,
                "dependent_jobs": dependent_jobs,
                "dependent_count": len(dependent_jobs),
                "dependents_checked": checked,
                "warning": warning,
                "message": message,
            }
            if check_exc is not None:
                data["dependency_check_error"] = exception_details(check_exc)
            return ToolResponse(data=data).model_dump()

        # A confirmed call may be rechecking after a clean preview, so a failed
        # check has to stop the delete rather than be reported after it.
        if check_exc is not None:
            error = (
                f"Did not delete ClusterTrainingRuntime '{name}': "
                "could not check which TrainJobs use it"
            )
            if is_k8s_forbidden(check_exc):
                return ToolError(
                    error=error,
                    error_code=ErrorCode.PERMISSION_DENIED,
                    details={
                        **exception_details(check_exc),
                        "hint": "Grant the server's service account list access to "
                        "TrainJobs in all namespaces, then retry",
                    },
                ).model_dump()
            return ToolError(
                error=error,
                error_code=ErrorCode.KUBERNETES_ERROR,
                details=exception_details(check_exc),
            ).model_dump()

        api.delete_cluster_custom_object(
            group=trainer_constants.GROUP,
            version=trainer_constants.VERSION,
            plural="clustertrainingruntimes",
            name=name,
            _request_timeout=mcp_utils.K8S_TIMEOUT,
        )

        result: dict[str, Any] = {
            "runtime": name,
            "deleted": True,
            "message": f"ClusterTrainingRuntime '{name}' deleted successfully",
            "dependent_jobs_affected": len(dependent_jobs),
        }
        return ToolResponse(data=result).model_dump()

    except Exception as e:
        logger.warning("delete_runtime(%s) failed: %s", name, e, exc_info=True)
        if is_k8s_not_found(e):
            return ToolError(
                error=f"ClusterTrainingRuntime '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED
            if is_k8s_forbidden(e)
            else ErrorCode.KUBERNETES_ERROR,
            details=exception_details(e),
        ).model_dump()
