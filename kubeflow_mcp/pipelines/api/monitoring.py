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

"""Monitoring tools for Kubeflow Pipelines runs."""

import http.client
import logging
import os
import re
import time
import urllib.request
from collections import deque
from typing import Any, NamedTuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, ToolResponse
from kubeflow_mcp.common.utils import (
    K8S_TIMEOUT,
    PIPELINES_TOKEN_ENV,
    PIPELINES_UI_URL_ENV,
    get_core_v1_api,
    get_pipelines_client,
    get_pipelines_ui_url,
)
from kubeflow_mcp.core.security import truncate_log_output, validate_k8s_name
from kubeflow_mcp.pipelines.api._common import (
    ARGO_NODE_ID_ANNOTATION,
    RUN_ID_LABEL,
    RUN_STATES,
    check_run_namespace,
    page_fields,
    pipelines_error,
    resolve_namespace,
    validate_display_name,
    validate_limit,
    validate_run_id,
)
from kubeflow_mcp.pipelines.types import run_node_ids, run_to_dict

logger = logging.getLogger(__name__)

MAX_TAIL_LINES = 1000
MAX_LOG_PODS = 10
# Total characters of log text across all pods in one response.
MAX_LOG_CHARS = 10_000
# Hard byte cap when streaming archived logs from KFP UI so a huge log cannot OOM the server.
MAX_ARCHIVED_LOG_BYTES = 1_048_576
# Total time budget across all archived log reads in one get_pipeline_logs call so a slow
# KFP UI cannot stall returning live Kubernetes logs already collected in the same response.
ARCHIVE_TOTAL_TIMEOUT_SECONDS = 10.0
# Argo, which runs KFP tasks, puts the user's step in the "main" container.
_STEP_CONTAINER = "main"
# KFP annotates launcher (user step executor) pods with this runtime role.
_LAUNCHER_ROLE = "launcher"
_ROLE_ANNOTATION = "pipelines.kubeflow.org/runtime-role"
# Argo records the node's full path, e.g. "wf(0).root(0).train-model(0).executor(0)".
_NODE_NAME_ANNOTATION = "workflows.argoproj.io/node-name"
_NODE_INDEX_RE = re.compile(r"\(\d+\)$")


def _strip_index(name: str) -> str:
    """Drop Argo's iteration suffix: ``train-model(0)`` -> ``train-model``."""
    return _NODE_INDEX_RE.sub("", name)


def _task_from_node_name(node_name: str | None) -> str | None:
    """Return the user task a pod runs, from its Argo node path.

    KFP records launcher pods under a task called ``executor``; the node path names
    the task that owns it (``...train-model(0).executor(0)`` -> ``train-model``).
    """
    parts = [_strip_index(part) for part in (node_name or "").split(".") if part]
    if not parts:
        return None
    if parts[-1] == "executor" and len(parts) > 1:
        return parts[-2]
    return parts[-1]


def _resolve_run_pods(run_id: str, run: Any, namespace: str) -> list[tuple[str | None, str, bool]]:
    """Map a run's Argo node IDs to real K8s pod names.

    KFP v2 / Argo 3.4+ uses ``POD_NAMES=v2``, where the pod names include the
    template name and differ from the Argo node IDs stored in the run's task details.
    This function lists live pods by the ``pipeline/runid`` label and maps them back
    to the run's recorded node IDs, naming each live pod after the task its Argo node
    path names (launcher pods are recorded under a task called ``executor``).

    Returns ``(task_display_name, pod, missing)`` triples. Workload (launcher) pods
    come before internal pods (drivers, cleaned-up IDs), so a DAG's internal entries
    never exhaust the read budget before the user's steps get read. ``missing`` is
    True for a recorded node no live pod of the run carries: once the run's pods
    were listed, such a node is a cleaned-up pod or a DAG node with no pod at all.
    """
    node_entries = run_node_ids(run)
    if not node_entries:
        return []

    try:
        api = get_core_v1_api()
        pod_list = api.list_namespaced_pod(
            namespace=namespace,
            label_selector=f"{RUN_ID_LABEL}={run_id}",
            _request_timeout=K8S_TIMEOUT,
        )
    except Exception as e:
        logger.warning("Could not list pods for run %s: %s", run_id, e)
        raise

    # Index live pods by their Argo node ID annotation. A single node ID can map to
    # multiple pods (driver + launcher); keep the launcher apart so the user's step
    # executor wins over the internal driver when a node ID maps to both.
    launcher_pods: dict[str, tuple[str, str | None]] = {}
    any_pods: dict[str, tuple[str, str | None]] = {}
    for pod in getattr(pod_list, "items", []) or []:
        meta = getattr(pod, "metadata", None)
        if meta is None:
            continue
        pod_name = getattr(meta, "name", None)
        if not pod_name:
            continue
        annotations = getattr(meta, "annotations", None) or {}
        node_id = annotations.get(ARGO_NODE_ID_ANNOTATION) or pod_name
        live = (pod_name, _task_from_node_name(annotations.get(_NODE_NAME_ANNOTATION)))
        if annotations.get(_ROLE_ANNOTATION, "") == _LAUNCHER_ROLE:
            launcher_pods.setdefault(node_id, live)
        any_pods.setdefault(node_id, live)
        any_pods.setdefault(pod_name, live)

    workload: list[tuple[str | None, str, bool]] = []
    unresolved: list[tuple[str | None, str, bool]] = []
    internal: list[tuple[str | None, str, bool]] = []
    for task_name, node_id in node_entries:
        live = launcher_pods.get(node_id)
        if live is not None:
            workload.append((live[1] or task_name, live[0], False))
            continue
        live = any_pods.get(node_id)
        if live is not None:
            internal.append((live[1] or task_name, live[0], False))
        else:
            # No live pod carries this node ID. Keep the recorded ID so it is reported
            # instead of silently skipped. When the run's pods could be listed it is
            # known to be gone; otherwise (older KFP, where recorded IDs are pod names)
            # it is still read.
            unresolved.append((task_name, node_id, bool(any_pods)))
    return [*workload, *unresolved, *internal]


def list_pipeline_runs(
    pipeline: str | None = None,
    experiment: str | None = None,
    status: str | None = None,
    limit: int = 50,
    page_token: str = "",
    namespace: str | None = None,
) -> dict[str, Any]:
    """List pipeline runs, newest pages first, optionally filtered.

    Args:
        pipeline: Only runs of this pipeline (display name).
        experiment: Only runs in this experiment (display name).
        status: Only runs in this state: ``pending``, ``running``, ``succeeded``,
            ``failed``, ``skipped``, ``canceling``, ``canceled`` or ``paused``.
        limit: Runs per page, 1 to 200. Defaults to 50.
        page_token: ``next_page_token`` from a previous call, to read the next page.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing ``runs`` (``run_id``, ``name``, ``state``,
        ``created_at``, ``finished_at``, ``error``, ...), ``next_page_token``,
        ``has_more`` and ``total``. The pipeline filter is applied after the
        server returns a page, so a page can hold fewer runs than ``limit``
        while ``has_more`` is still true. Runs whose namespace cannot be
        verified against the requested one are dropped (fail-closed) and the
        count is reported in ``runs_filtered``.
    """
    for value, field in ((pipeline, "pipeline"), (experiment, "experiment")):
        if value is not None:
            err = validate_display_name(value, field)
            if err is not None:
                return err.model_dump()

    normalized_status = status.strip().lower() if isinstance(status, str) else status
    if normalized_status is not None and normalized_status not in RUN_STATES:
        return ToolError(
            error=f"Unsupported status '{status}'",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"supported_statuses": sorted(RUN_STATES)},
        ).model_dump()

    limit_err = validate_limit(limit)
    if limit_err is not None:
        return limit_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        client = get_pipelines_client(ns)
        response = client.list_runs(
            pipeline=pipeline,
            experiment=experiment,
            status=normalized_status,
            page_token=page_token or "",
            page_size=limit,
        )
        # The same fail-closed namespace verification get_pipeline_run applies: the
        # SDK can return runs whose experiment belongs to another namespace (or carries
        # none at all on standalone KFP), and listing must not expose what the direct
        # read would deny. Unverifiable runs are dropped, never reported.
        runs: list[dict[str, Any]] = []
        filtered = 0
        for raw_run in getattr(response, "runs", None) or []:
            if check_run_namespace(client, raw_run, ns) is not None:
                filtered += 1
                continue
            runs.append(run_to_dict(raw_run))
        data: dict[str, Any] = {"runs": runs, "namespace": ns, **page_fields(response)}
        if filtered:
            data["runs_filtered"] = filtered
        return ToolResponse(data=data).model_dump()
    except Exception as e:
        return pipelines_error(e, "list pipeline runs").model_dump()


def get_pipeline_run(run_id: str, namespace: str | None = None) -> dict[str, Any]:
    """Get a pipeline run: its state, error, parameters and task states.

    Args:
        run_id: Run ID (a UUID) from ``list_pipeline_runs()`` or ``create_pipeline_run()``.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing the run fields plus ``parameters``, ``tasks``
        (``name``, ``state``, ``pod_name``, ``error``, ``execution_id``,
        ``start_time``, ``end_time``, ``inputs``, ``outputs``) and ``next_steps``.
    """
    id_err = validate_run_id(run_id)
    if id_err is not None:
        return id_err.model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        client = get_pipelines_client(ns)
        run = client.get_run(run_id)
        run_ns_err = check_run_namespace(client, run, ns)
        if run_ns_err is not None:
            return run_ns_err.model_dump()
        data = run_to_dict(run, include_details=True)
        state = data.get("state")
        if state == "failed":
            data["next_steps"] = [
                f"get_pipeline_logs(run_id='{run_id}') to read the failed task's output",
                f"retry_pipeline_run(run_id='{run_id}') to preview a retry",
            ]
        elif state in ("pending", "running"):
            data["next_steps"] = [f"get_pipeline_run(run_id='{run_id}') again to follow it"]
        return ToolResponse(data=data).model_dump()
    except Exception as e:
        return pipelines_error(e, f"get pipeline run '{run_id}'").model_dump()


def _read_pod_log(pod: str, namespace: str, tail_lines: int) -> str:
    api = get_core_v1_api()
    try:
        return api.read_namespaced_pod_log(
            name=pod,
            namespace=namespace,
            container=_STEP_CONTAINER,
            tail_lines=tail_lines,
            _request_timeout=K8S_TIMEOUT,
        )
    except Exception as e:
        # Pods without a "main" container (e.g. KFP driver pods) answer 400; read the
        # pod's default container instead.
        if getattr(e, "status", None) != 400:
            raise
        logger.debug(
            "Pod %s has no %r container (HTTP 400); reading its default container",
            pod,
            _STEP_CONTAINER,
        )
        return api.read_namespaced_pod_log(
            name=pod, namespace=namespace, tail_lines=tail_lines, _request_timeout=K8S_TIMEOUT
        )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so bearer tokens are never forwarded to another host."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise HTTPError(req.full_url, code, f"Redirect refused: {msg}", headers, fp)


class _ArchivedLogResult(NamedTuple):
    logs: str | None
    archive_truncated: bool = False
    error: str | None = None


def _archive_auth_error(status: int, token_withheld: bool) -> str:
    if token_withheld:
        return (
            f"pod no longer exists; archived log lookup rejected (HTTP {status}) because "
            f"{PIPELINES_TOKEN_ENV} is only sent over HTTPS — use an https:// "
            f"{PIPELINES_UI_URL_ENV}"
        )
    return (
        f"pod no longer exists; archived log lookup unauthorized (HTTP {status}); "
        f"check {PIPELINES_TOKEN_ENV} and KFP UI access permissions"
    )


def _apply_archived_result(entry: dict[str, Any], archived: _ArchivedLogResult) -> None:
    if archived.logs is not None:
        entry["logs"] = archived.logs
        entry["source"] = "archived"
        if archived.archive_truncated:
            entry["archive_truncated"] = True
            entry["note"] = (
                f"Archived log exceeded {MAX_ARCHIVED_LOG_BYTES} bytes; showing lines from "
                f"the first {MAX_ARCHIVED_LOG_BYTES} bytes rather than the final tail."
            )
    elif archived.error:
        entry["error"] = archived.error
    else:
        entry["error"] = "pod no longer exists"


_CREATEDAT_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:$|[T\s])")


def _format_createdat(created_at: str | None) -> str | None:
    """Extract ``YYYY-MM-DD`` for KFP UI's date-partitioned archive key."""
    if not isinstance(created_at, str):
        return None
    match = _CREATEDAT_DATE_RE.match(created_at.strip())
    return match.group(1) if match else None


def _expected_content_length(headers: Any) -> int | None:
    raw_len = (headers or {}).get("Content-Length")
    if raw_len is None:
        return None
    try:
        parsed_len = int(str(raw_len).strip())
    except ValueError:
        return None
    return parsed_len if parsed_len >= 0 else None


def _archive_budget_error() -> str:
    return (
        f"pod no longer exists; archived log fallback time budget "
        f"({ARCHIVE_TOTAL_TIMEOUT_SECONDS:g}s) exceeded — pass task=... to query a "
        f"specific pod or check {PIPELINES_UI_URL_ENV}"
    )


def _remaining_archive_timeout(deadline: float | None) -> float | None:
    if deadline is None:
        return float(K8S_TIMEOUT)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    return min(float(K8S_TIMEOUT), remaining)


def _read_archive_stream(
    resp: Any,
    tail_lines: int,
    run_id: str,
    namespace: str,
    pod: str,
    *,
    deadline: float | None = None,
) -> _ArchivedLogResult:
    headers = getattr(resp, "headers", None) or {}
    content_type = headers.get("Content-Type", "").lower()
    if any(html_type in content_type for html_type in ("text/html", "application/xhtml")):
        logger.debug("Ignoring HTML response from archived log endpoint for pod %s", pod)
        return _ArchivedLogResult(logs=None)

    window: deque[str] = deque(maxlen=tail_lines)
    bytes_read = 0
    while bytes_read < MAX_ARCHIVED_LOG_BYTES:
        if deadline is not None and time.monotonic() >= deadline:
            logger.warning(
                "Archived log stream exceeded total time budget for run_id=%s namespace=%s pod=%s",
                run_id,
                namespace,
                pod,
            )
            return _ArchivedLogResult(logs=None, error=_archive_budget_error())
        raw_line = resp.readline(MAX_ARCHIVED_LOG_BYTES - bytes_read)
        if not raw_line:
            break
        bytes_read += len(raw_line)
        window.append(raw_line.decode("utf-8", errors="replace"))

    expected_len = _expected_content_length(headers)
    if (
        expected_len is not None
        and bytes_read < expected_len
        and bytes_read < MAX_ARCHIVED_LOG_BYTES
    ):
        logger.warning(
            "Archived log response ended early (%s/%s bytes) for run_id=%s namespace=%s pod=%s",
            bytes_read,
            expected_len,
            run_id,
            namespace,
            pod,
        )
        return _ArchivedLogResult(
            logs=None,
            error=(
                f"pod no longer exists; archived log stream ended early "
                f"({bytes_read}/{expected_len} bytes) — retry or check {PIPELINES_UI_URL_ENV}"
            ),
        )

    archive_truncated = False
    if bytes_read >= MAX_ARCHIVED_LOG_BYTES:
        if expected_len is not None and expected_len > bytes_read:
            archive_truncated = True
        elif deadline is not None and time.monotonic() >= deadline:
            archive_truncated = True
        else:
            archive_truncated = bool(resp.read(1))
    return _ArchivedLogResult(logs="".join(window), archive_truncated=archive_truncated)


def _read_archived_pod_log(
    pod: str,
    run_id: str,
    namespace: str,
    tail_lines: int,
    *,
    base_url: str | None = None,
    created_at: str | None = None,
    deadline: float | None = None,
) -> _ArchivedLogResult:
    """Fetch archived pod logs from the KFP UI ``/k8s/pod/logs`` endpoint when configured.

    Returns an ``_ArchivedLogResult`` with trailing ``tail_lines`` lines (bounded by
    ``MAX_ARCHIVED_LOG_BYTES``), ``archive_truncated`` if the archive exceeded the byte
    cap, or an actionable error string when an operational lookup failure occurred.
    """
    resolved_url = base_url if base_url is not None else get_pipelines_ui_url()
    if not resolved_url:
        return _ArchivedLogResult(logs=None)
    timeout = _remaining_archive_timeout(deadline)
    if timeout is None:
        logger.warning(
            "Skipping archived log lookup (total time budget exceeded) for "
            "run_id=%s namespace=%s pod=%s",
            run_id,
            namespace,
            pod,
        )
        return _ArchivedLogResult(logs=None, error=_archive_budget_error())
    params: dict[str, str] = {"podname": pod, "runid": run_id, "podnamespace": namespace}
    createdat_date = _format_createdat(created_at)
    if createdat_date:
        params["createdat"] = createdat_date
    url = f"{resolved_url}/k8s/pod/logs?{urlencode(params)}"
    headers: dict[str, str] = {"Accept": "text/plain"}
    token = os.environ.get(PIPELINES_TOKEN_ENV, "").strip()
    token_withheld = False
    if token:
        if urlparse(resolved_url).scheme == "https":
            headers["Authorization"] = f"Bearer {token}"
        else:
            token_withheld = True
            logger.warning(
                "Withholding %s for archived log lookup on non-HTTPS %s "
                "(run_id=%s, namespace=%s, pod=%s)",
                PIPELINES_TOKEN_ENV,
                PIPELINES_UI_URL_ENV,
                run_id,
                namespace,
                pod,
            )
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 404:
                return _ArchivedLogResult(logs=None)
            if status in (401, 403):
                logger.warning(
                    "Archived log lookup unauthorized (HTTP %s) for run_id=%s namespace=%s pod=%s",
                    status,
                    run_id,
                    namespace,
                    pod,
                )
                return _ArchivedLogResult(
                    logs=None, error=_archive_auth_error(status, token_withheld)
                )
            if status != 200:
                logger.warning(
                    "Archived log lookup returned HTTP %s for run_id=%s namespace=%s pod=%s",
                    status,
                    run_id,
                    namespace,
                    pod,
                )
                return _ArchivedLogResult(
                    logs=None,
                    error=(
                        f"pod no longer exists; archived log endpoint returned HTTP {status} — "
                        f"check {PIPELINES_UI_URL_ENV} health"
                    ),
                )
            return _read_archive_stream(resp, tail_lines, run_id, namespace, pod, deadline=deadline)
    except HTTPError as e:
        if e.code == 404:
            logger.debug("No archived log found (HTTP 404) for pod %s", pod)
            return _ArchivedLogResult(logs=None)
        logger.warning(
            "Archived log lookup failed (HTTP %s) for run_id=%s namespace=%s pod=%s",
            e.code,
            run_id,
            namespace,
            pod,
            exc_info=True,
        )
        if e.code in (401, 403):
            return _ArchivedLogResult(logs=None, error=_archive_auth_error(e.code, token_withheld))
        return _ArchivedLogResult(
            logs=None,
            error=(
                f"pod no longer exists; archived log lookup failed (HTTP {e.code}) — "
                f"check {PIPELINES_UI_URL_ENV} availability"
            ),
        )
    except (URLError, OSError, TimeoutError, UnicodeError, http.client.HTTPException) as e:
        logger.warning(
            "Archived log lookup failed for run_id=%s namespace=%s pod=%s: %s",
            run_id,
            namespace,
            pod,
            e,
            exc_info=True,
        )
        return _ArchivedLogResult(
            logs=None,
            error=(
                f"pod no longer exists; archived log lookup failed ({type(e).__name__}) — "
                f"verify {PIPELINES_UI_URL_ENV} connectivity"
            ),
        )


def _read_pod_logs(
    pods: list[tuple[str | None, str, bool]],
    run_id: str,
    namespace: str,
    tail_lines: int,
    *,
    ui_url: str | None = None,
    created_at: str | None = None,
) -> list[dict[str, Any]]:
    """Read each pod's log tail, sharing the character budget among pods that return logs."""
    results: list[dict[str, Any]] = []
    archive_deadline: float | None = None

    def _lookup_archived(pod_name: str) -> _ArchivedLogResult:
        nonlocal archive_deadline
        if not ui_url:
            return _ArchivedLogResult(logs=None)
        if archive_deadline is None:
            archive_deadline = time.monotonic() + ARCHIVE_TOTAL_TIMEOUT_SECONDS
        return _read_archived_pod_log(
            pod_name,
            run_id,
            namespace,
            tail_lines,
            base_url=ui_url,
            created_at=created_at,
            deadline=archive_deadline,
        )

    for name, pod, missing in pods:
        entry: dict[str, Any] = {"task": name, "pod": pod}
        if validate_k8s_name(pod, "pod") is not None:
            entry["error"] = "invalid pod name"
        elif missing:
            _apply_archived_result(entry, _lookup_archived(pod))
        else:
            try:
                # Cap per-pod live text immediately so multi-pod large lines stay memory-bounded.
                raw_live = _read_pod_log(pod, namespace, tail_lines) or ""
                entry["logs"] = truncate_log_output(raw_live, MAX_LOG_CHARS)
            except Exception as e:
                status = getattr(e, "status", None)
                if status == 404:
                    _apply_archived_result(entry, _lookup_archived(pod))
                else:
                    entry["error"] = f"could not read logs: {e}"
                logger.debug("Reading logs of pod %s failed: %s", pod, e)
        results.append(entry)

    # Share the character budget only among pods that actually returned log text so
    # missing pods without archives never shrink live pod output.
    with_logs = [entry for entry in results if "logs" in entry]
    budget = MAX_LOG_CHARS // max(1, len(with_logs))
    for entry in with_logs:
        entry["logs"] = truncate_log_output(entry["logs"], budget)
    return results


def get_pipeline_logs(
    run_id: str,
    task: str | None = None,
    tail_lines: int = 200,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Get the logs of a pipeline run's task pods.

    Pods are taken from the run's own task details, so only pods that belong to this
    run are read. Live pods are read from Kubernetes first; if a pod has already been
    cleaned up (404) and ``KUBEFLOW_MCP_PIPELINES_UI_URL`` is configured, archived logs
    are fetched from the KFP UI ``/k8s/pod/logs`` endpoint.

    Args:
        run_id: Run ID (a UUID).
        task: Only pods of the task with this name; ``train`` and ``train(0)`` both
            match. Reads up to 10 pods when omitted.
        tail_lines: Last lines to read per pod, 1 to 1000. Defaults to 200.
        namespace: K8s namespace. Uses the configured default when omitted.

    Returns:
        dict: Response containing ``pods`` (``task``, ``pod``, ``logs`` or ``error``),
        ``pods_truncated`` and ``tasks`` (task names, for the ``task`` filter).
    """
    id_err = validate_run_id(run_id)
    if id_err is not None:
        return id_err.model_dump()
    if task is not None:
        task_err = validate_display_name(task, "task")
        if task_err is not None:
            return task_err.model_dump()
    if (
        not isinstance(tail_lines, int)
        or isinstance(tail_lines, bool)
        or not 1 <= tail_lines <= MAX_TAIL_LINES
    ):
        return ToolError(
            error=f"tail_lines must be between 1 and {MAX_TAIL_LINES}, got {tail_lines}",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    ns, ns_err = resolve_namespace(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        client = get_pipelines_client(ns)
        run = client.get_run(run_id)
        run_ns_err = check_run_namespace(client, run, ns)
        if run_ns_err is not None:
            return run_ns_err.model_dump()
    except Exception as e:
        return pipelines_error(e, f"get pipeline run '{run_id}'").model_dump()

    try:
        all_pods = _resolve_run_pods(run_id, run, ns)
    except Exception as e:
        return pipelines_error(e, f"resolve pods for run '{run_id}'").model_dump()
    task_names = sorted({name for name, _, _ in all_pods if name})
    wanted = _strip_index(task) if task is not None else None
    pods = [
        entry
        for entry in all_pods
        if wanted is None or (entry[0] is not None and _strip_index(entry[0]) == wanted)
    ]
    # The same real pod can be recorded under more than one node entry (a task's own
    # entry and its parents child list); read each pod once.
    seen: set[str] = set()
    deduped: list[tuple[str | None, str, bool]] = []
    for entry in pods:
        if entry[1] in seen:
            continue
        seen.add(entry[1])
        deduped.append(entry)
    pods = deduped
    if task is not None and not pods:
        return ToolError(
            error=f"No pods recorded for task '{task}' in run '{run_id}'",
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
            details={"tasks": task_names},
        ).model_dump()

    run_summary = run_to_dict(run)
    created_at = run_summary.get("created_at")
    ui_url = get_pipelines_ui_url()
    pod_results = _read_pod_logs(
        pods[:MAX_LOG_PODS],
        run_id,
        ns,
        tail_lines,
        ui_url=ui_url,
        created_at=created_at if isinstance(created_at, str) else None,
    )
    data: dict[str, Any] = {
        "run_id": run_id,
        "state": run_summary.get("state"),
        "pods": pod_results,
        "pods_truncated": len(pods) > MAX_LOG_PODS,
        "tasks": task_names,
    }
    if pod_results and all(
        str(p.get("error", "")).startswith("pod no longer exists") for p in pod_results
    ):
        if ui_url:
            data["hint"] = (
                "Pods for this run were cleaned up and no archived logs were returned by "
                f"the KFP UI endpoint. Use get_pipeline_run(run_id='{run_id}') for task "
                "timing, errors, and output artifact IDs, and ensure Argo archiveLogs is "
                "enabled on the cluster."
            )
        else:
            data["hint"] = (
                "Pods for this run have been cleaned up by Kubernetes/Argo. Use "
                f"get_pipeline_run(run_id='{run_id}') for task timing, errors, and output "
                f"artifact IDs, or configure {PIPELINES_UI_URL_ENV} with Argo archiveLogs "
                "enabled to read archived logs."
            )
    return ToolResponse(data=data).model_dump()
