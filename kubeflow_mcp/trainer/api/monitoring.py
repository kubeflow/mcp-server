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

"""Monitoring tools for training job logs and events."""

import codecs
import logging
import re
from collections.abc import Callable
from typing import Any

from kubeflow.trainer.constants import constants as trainer_constants

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.failures import extract_failure_hint
from kubeflow_mcp.common.types import (
    ToolError,
    ToolResponse,
    exception_details,
    is_k8s_forbidden,
    is_k8s_not_found,
)
from kubeflow_mcp.common.utils import (
    K8S_TIMEOUT,
    get_core_v1_api,
    get_trainer_client_for_namespace,
    get_trainer_effective_namespace,
    get_training_job_status,
    get_training_pod_step,
)
from kubeflow_mcp.core.security import (
    check_namespace_allowed,
    truncate_log_output,
    validate_k8s_name,
)
from kubeflow_mcp.trainer.api.pod_diagnostics import get_training_pod_diagnostics

logger = logging.getLogger(__name__)

MAX_LOG_LINES = 1000
MAX_LINE_CHARS = 2000
MAX_CURSOR_CHARS = 9000  # Response size cap: max characters per cursor-mode page
MAX_LOG_BUFFER_LINES = 10000
MAX_LOG_BUFFER_BYTES = 8 * 1024 * 1024
MAX_TAIL_LOG_BYTES = 1024 * 1024
LOG_READ_CHUNK_BYTES = 8192
_LINE_ENDINGS = ("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
MAX_EVENT_LIMIT = 500
MAX_WAIT_TIMEOUT = 3600
MIN_POLLING_INTERVAL = 1
_TARGET_STATUS_ALIASES = {"Succeeded": "Complete"}
_VALID_TARGET_STATUSES = frozenset({"Complete", "Failed", "Running", "Created"})


def _is_pod_for_step(pod: Any, step: str) -> bool:
    """Return whether a JobSet pod corresponds to the requested TrainJob step.

    Mirrors how the SDK names steps: launcher and node pods are ``<role>-<completion
    index>`` (all nodes share one ReplicatedJob), initializer pods are the role alone.
    """
    return get_training_pod_step(pod) == step


def _read_bounded_log_lines(response: Any) -> tuple[list[str], bool]:
    """Read a bounded prefix, returning (complete lines, more data observed).

    Do not access response.data or use the SDK's follow=False iterator: both
    preload the entire body. A one-byte probe distinguishes exact limits from
    truncation. An incomplete line at the byte limit is not a cursor position.
    Close before releasing an unread response so it cannot poison the pool.
    """
    lines: list[str] = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    consumed = 0
    try:
        while True:
            remaining = MAX_LOG_BUFFER_BYTES - consumed
            chunk = response.read(amt=min(LOG_READ_CHUNK_BYTES, remaining + 1))
            eof = not chunk
            byte_limit_reached = len(chunk) > remaining
            consumed += min(len(chunk), remaining)
            parts = (pending + decoder.decode(chunk[:remaining], final=eof)).splitlines(
                keepends=True
            )
            pending = ""
            for index, part in enumerate(parts):
                # A CR at a chunk boundary may be the first half of CRLF.
                incomplete = not part.endswith(_LINE_ENDINGS) or (
                    part.endswith("\r") and index == len(parts) - 1
                )
                if incomplete and not eof:
                    pending = part
                    break
                if len(lines) == MAX_LOG_BUFFER_LINES:
                    return lines, True
                lines.append(part.splitlines()[0])
            if byte_limit_reached:
                return lines, True
            if eof:
                return lines, False
            if len(lines) == MAX_LOG_BUFFER_LINES:
                return lines, bool(pending or decoder.getstate()[0] or response.read(amt=1))
    finally:
        _close_log_response(response)


def _close_log_response(response: Any) -> None:
    """Close and release a streamed log response so pooled connections stay clean."""
    try:
        response.close()
    finally:
        response.release_conn()


def _resolve_active_step_target(client: Any, name: str, step: str) -> tuple[str, str] | None:
    """Return ``(pod_name, container)`` for an active (non-Pending) TrainJob step."""
    for job_step in client.get_job(name=name).steps:
        if (
            job_step.name == step
            and job_step.status != trainer_constants.POD_PENDING
            and job_step.pod_name
        ):
            return job_step.pod_name, re.sub(r"-\d+$", "", step)
    return None


def _read_bounded_tail_bytes(response: Any, limit_bytes: int) -> bytes:
    """Read at most ``limit_bytes`` bytes in chunks, closing and releasing the response."""
    chunks = bytearray()
    try:
        while len(chunks) < limit_bytes:
            chunk = response.read(amt=min(LOG_READ_CHUNK_BYTES, limit_bytes - len(chunks)))
            if not chunk:
                break
            chunks.extend(chunk)
    finally:
        _close_log_response(response)
    return bytes(chunks)


def _read_bounded_tail_lines(
    read_log: Callable[[int], Any],
    tail_lines: int,
    limit_bytes: int,
) -> tuple[list[str], bool]:
    """Read up to ``tail_lines`` trailing lines within ``limit_bytes`` per API call.

    Kubernetes applies ``limit_bytes`` from the start of the ``tail_lines`` window, so an
    oversized line early in the window can cut off the newest output. When a read fills
    ``limit_bytes``, shrink ``tail_lines`` down to 1 so the tail survives; report
    ``byte_capped=True`` when even a single-line read hits ``limit_bytes``.
    """
    lines = max(1, tail_lines)
    while True:
        body = _read_bounded_tail_bytes(read_log(lines), limit_bytes)
        byte_capped = len(body) >= limit_bytes
        if lines == 1 or not byte_capped:
            text = body.decode("utf-8", errors="replace")
            return (text.splitlines()[-tail_lines:] if text else []), byte_capped
        lines = max(1, lines // 4)


def _collect_cursor_log_lines(
    client: Any, name: str, step: str, namespace: str | None
) -> tuple[list[str], bool]:
    """Resolve the same step as the SDK, but stream its pod logs directly."""
    target = _resolve_active_step_target(client, name, step)
    if target is None:
        return [], False
    pod_name, container = target
    response = get_core_v1_api().read_namespaced_pod_log(
        name=pod_name,
        namespace=get_trainer_effective_namespace(namespace),
        container=container,
        follow=False,
        _preload_content=False,
        _request_timeout=K8S_TIMEOUT,
    )
    return _read_bounded_log_lines(response)


def _collect_tail_log_lines(
    client: Any, name: str, step: str, namespace: str | None, tail_lines: int
) -> tuple[list[str], bool]:
    """Resolve the active step and read bounded trailing pod logs directly."""
    target = _resolve_active_step_target(client, name, step)
    if target is None:
        return [], False
    pod_name, container = target
    core = get_core_v1_api()
    eff_ns = get_trainer_effective_namespace(namespace)
    return _read_bounded_tail_lines(
        lambda lines: core.read_namespaced_pod_log(
            name=pod_name,
            namespace=eff_ns,
            container=container,
            follow=False,
            tail_lines=lines,
            limit_bytes=MAX_TAIL_LOG_BYTES,
            _preload_content=False,
            _request_timeout=K8S_TIMEOUT,
        ),
        tail_lines=tail_lines,
        limit_bytes=MAX_TAIL_LOG_BYTES,
    )


def _collect_log_lines(
    client: Any,
    name: str,
    step: str,
    namespace: str | None,
    cursor_mode: bool,
    tail_lines: int = MAX_LOG_LINES,
) -> tuple[list[str], bool, bool, str | None]:
    """Fetch log lines and attempt the previous-container fallback if empty.

    Returns (log_lines, fallback_was_used, truncated_by_guardrail, availability_hint).
    """
    if cursor_mode:
        log_lines, truncated = _collect_cursor_log_lines(client, name, step, namespace)
    else:
        log_lines, truncated = _collect_tail_log_lines(
            client, name, step, namespace, tail_lines=tail_lines
        )
    if log_lines or truncated:
        return log_lines, False, truncated, None

    # Primary path empty — try previous-container (crash) logs.
    availability_hint = None
    try:
        eff_ns = get_trainer_effective_namespace(namespace)
        v1 = get_core_v1_api()
        pods = v1.list_namespaced_pod(
            namespace=eff_ns,
            label_selector=trainer_constants.POD_LABEL_SELECTOR.format(trainjob_name=name),
        )
        # Same container the SDK reads for the step: "node-1" -> "node".
        container = re.sub(r"-\d+$", "", step)
        matching_pods = [pod for pod in pods.items if _is_pod_for_step(pod, step)]
        if not matching_pods and pods.items:
            steps = {get_training_pod_step(pod) for pod in pods.items}
            available_steps = sorted(s for s in steps if s)
            availability_hint = f"Step '{step}' has no matching pods in this job. "
            availability_hint += (
                f"Available steps: {', '.join(available_steps)}."
                if available_steps
                else "Use get_training_job to inspect the current steps."
            )
        elif not matching_pods:
            availability_hint = (
                "No pods remain for the requested step; they may not have been created yet "
                "or may have been deleted. Empty logs do not prove the job produced no output. "
                "Check get_training_job and get_training_events; use retained cluster logs "
                "for deleted pods."
            )
        for pod in matching_pods:
            try:
                if cursor_mode:
                    response = v1.read_namespaced_pod_log(
                        name=pod.metadata.name,
                        namespace=eff_ns,
                        container=container,
                        previous=True,
                        tail_lines=MAX_LOG_LINES,
                        _preload_content=False,
                        _request_timeout=K8S_TIMEOUT,
                    )
                    log_lines, truncated = _read_bounded_log_lines(response)
                    if log_lines or truncated:
                        return log_lines, True, truncated, None
                    continue
                tail_lines_read, byte_capped = _read_bounded_tail_lines(
                    lambda lines, pod_name=pod.metadata.name: v1.read_namespaced_pod_log(
                        name=pod_name,
                        namespace=eff_ns,
                        container=container,
                        previous=True,
                        tail_lines=lines,
                        limit_bytes=MAX_TAIL_LOG_BYTES,
                        _preload_content=False,
                        _request_timeout=K8S_TIMEOUT,
                    ),
                    tail_lines=tail_lines,
                    limit_bytes=MAX_TAIL_LOG_BYTES,
                )
                if tail_lines_read or byte_capped:
                    return tail_lines_read, True, byte_capped, None
            except Exception as e:
                logger.debug(
                    "Failed to read previous pod logs for pod %s/%s: %s",
                    eff_ns,
                    pod.metadata.name,
                    e,
                )
    except Exception as e:
        availability_hint = (
            "No logs were retrieved and pod log availability could not be verified. "
            "Check namespace permissions and get_training_events before inferring a cause."
        )
        logger.debug(
            "Previous-log fallback failed for job %s (namespace=%s): %s",
            name,
            namespace,
            e,
        )
    return log_lines, True, False, availability_hint


def _cursor_response(
    name: str,
    step: str,
    log_lines: list[str],
    since_line: int,
    effective_max: int,
    truncated_by_buffer: bool = False,
) -> dict[str, Any]:
    """Build the cursor-mode response dict. Called only when since_line is set."""
    total = len(log_lines)

    if since_line == total and not truncated_by_buffer:
        return ToolResponse(
            data={
                "job": name,
                "step": step,
                "logs": "",
                "lines": 0,
                "next_offset": since_line,
                "total_lines": total,
            }
        ).model_dump()

    if since_line > total and not truncated_by_buffer:
        return ToolResponse(
            data={
                "job": name,
                "step": step,
                "logs": "",
                "lines": 0,
                "next_offset": 0,
                "total_lines": total,
                "log_reset": True,
            }
        ).model_dump()

    page = log_lines[since_line : since_line + effective_max]
    out_lines: list[str] = []
    char_budget = MAX_CURSOR_CHARS
    for line in page:
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + "...[truncated]"
        cost = len(line) + (1 if out_lines else 0)
        if out_lines and cost > char_budget:
            break
        out_lines.append(line)
        char_budget -= cost
        if char_budget <= 0:
            break

    # Skip truncate_log_output: per-line cap + char_budget are the backstop;
    # truncate_log_output would eat lines silently while next_offset already advanced.
    data: dict[str, Any] = {
        "job": name,
        "step": step,
        "logs": "\n".join(out_lines),
        "lines": len(out_lines),
        "next_offset": since_line + len(out_lines),
        "total_lines": total,
    }
    if truncated_by_buffer:
        data["truncated_by_guardrail"] = True
        data["buffer_limit"] = MAX_LOG_BUFFER_LINES
        data["buffer_limit_bytes"] = MAX_LOG_BUFFER_BYTES
    hint = extract_failure_hint("\n".join(log_lines[-MAX_LOG_LINES:]))
    if hint:
        data["failure_hint"] = hint
        data["next_steps"] = [
            f"Detected {hint['category']}: {hint['suggestion']}",
            "Read trainer://guides/troubleshooting for detailed fixes",
        ]
    if truncated_by_buffer and data["next_offset"] >= total:
        data["stop_reason"] = "buffer_limit"
        data.setdefault("next_steps", []).append(
            "Log buffer cap reached. Only a prefix of this step's logs was read; "
            "total_lines is the number of complete lines collected, not the full log size. "
            "Stop polling this cursor; do not restart from zero. "
            "For recent logs, use kubectl logs for the step's pod/container with "
            "--tail=1000 --limit-bytes=8388608. Live streaming is not supported by this tool."
        )
    return ToolResponse(data=data).model_dump()


def get_training_logs(
    name: str,
    step: str = "node-0",
    namespace: str | None = None,
    follow: bool = False,
    since_line: int | None = None,
    max_lines: int | None = None,
) -> dict[str, Any]:
    """Get pod logs from a training job.

    Args:
        name: TrainJob name.
        step: Node/worker to get logs from. Defaults to ``node-0``.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.
        follow: Stream logs continuously (not supported in MCP context).
        since_line: Start of cursor window. When set, enables cursor mode: returns
            lines ``[since_line : since_line + max_lines]`` and adds ``next_offset``
            and ``total_lines`` to the response. Echo ``next_offset`` back as
            ``since_line`` on the next call to poll incrementally. A page may have
            fewer than ``max_lines`` lines due to the char budget; use ``next_offset``
            to advance, not page length — a short page does not mean end of log.
            Reads at most 10,000 complete lines or 8 MiB of log content, plus bounded
            lookahead. When ``stop_reason`` is ``buffer_limit``, stop polling this
            cursor: later lines are unavailable through this bounded prefix.
        max_lines: Lines per page. Tail mode default: 1000. Cursor mode
            default: 200. Clamped to [1, 1000].

    Returns:
        dict: Response containing:

        - ``job`` (str): Job name
        - ``step`` (str): Node name
        - ``logs`` (str): Log output
        - ``lines`` (int): Number of log lines in this response
        - ``incomplete`` (bool): *Tail mode only, when true.* Present when the newest
          log record reached the 1 MiB read cap, so its newest bytes may have been
          omitted.
        - ``warning`` (str): *Tail mode only, when incomplete.* Advises checking the
          full record with ``kubectl logs``.
        - ``next_offset`` (int): *Cursor mode only.* Echo as ``since_line`` next call.
        - ``total_lines`` (int): *Cursor mode only.* Complete lines collected; a lower
          bound on the full log size when ``truncated_by_guardrail`` is true.
        - ``log_reset`` (bool): *Cursor mode only.* True when EOF was observed and
          ``since_line > total_lines``; restart from 0.
        - ``truncated_by_guardrail`` (bool): *Cursor mode only.* More data was observed
          beyond the line or byte limit. The limit fields describe both budgets.
        - ``stop_reason`` (str): *Cursor mode only.* ``buffer_limit`` when this page
          reaches or starts beyond the bounded prefix. Do not retry or reset the cursor.

    Raises:
        ToolError: If job not found (``RESOURCE_NOT_FOUND``) or cursor used with crash
            logs (``VALIDATION_ERROR``).
    """
    name_err = validate_k8s_name(name)
    if name_err is not None:
        return name_err.model_dump()

    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    if since_line is not None and since_line < 0:
        return ToolError(
            error="since_line must be >= 0",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    _effective_max = (
        max(1, min(max_lines, MAX_LOG_LINES))
        if max_lines is not None
        else (200 if since_line is not None else MAX_LOG_LINES)
    )

    try:
        if follow:
            return ToolResponse(
                data={
                    "job": name,
                    "step": step,
                    "logs": "Streaming not supported in MCP context. Use follow=False.",
                    "lines": 1,
                }
            ).model_dump()

        client = get_trainer_client_for_namespace(namespace)
        log_lines, _fallback_was_used, truncated, availability_hint = _collect_log_lines(
            client,
            name,
            step,
            namespace,
            cursor_mode=since_line is not None,
            tail_lines=_effective_max,
        )

        if since_line is not None and _fallback_was_used and (log_lines or truncated):
            return ToolError(
                error=(
                    "cursor mode unavailable: active container logs empty"
                    " (pod may have restarted); call without since_line to read"
                    " previous-container logs"
                ),
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()

        # ── Cursor mode ──────────────────────────────────────────────────────
        if since_line is not None:
            result = _cursor_response(name, step, log_lines, since_line, _effective_max, truncated)
            if availability_hint:
                result["data"]["next_steps"] = [availability_hint]
            return result

        # ── Tail mode ─────────────────────────────────────────────────────────
        if len(log_lines) > _effective_max:
            log_lines = log_lines[-_effective_max:]

        logs = "\n".join(log_lines)
        sanitized = truncate_log_output(logs)

        data: dict[str, Any] = {
            "job": name,
            "step": step,
            "logs": sanitized,
            "lines": len(sanitized.splitlines()) if sanitized else 0,
        }
        if truncated:
            data["incomplete"] = True
            data["warning"] = (
                f"The newest log record reached the {MAX_TAIL_LOG_BYTES}-byte read cap, so its "
                "newest bytes may have been omitted. Use kubectl logs to inspect the full record."
            )
        if availability_hint:
            data["next_steps"] = [availability_hint]

        hint = extract_failure_hint(logs)
        if hint:
            data["failure_hint"] = hint
            data["next_steps"] = [
                f"Detected {hint['category']}: {hint['suggestion']}",
                "Read trainer://guides/troubleshooting for detailed fixes",
            ]

        return ToolResponse(data=data).model_dump()

    except Exception as e:
        if is_k8s_not_found(e):
            return ToolError(
                error=f"Training job '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
                hint="Use list_training_jobs to find available jobs",
                details=exception_details(e),
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            hint="Read trainer://guides/troubleshooting",
            details=exception_details(e),
        ).model_dump()


def get_training_events(
    name: str,
    namespace: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Get Kubernetes events for a training job.

    Useful for debugging pending jobs (scheduling issues) or failures.

    Args:
        name: TrainJob name.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.
        limit: Maximum events to return; the most recent ones are kept.
            Defaults to 50.

    Returns:
        dict: Response containing:

        - ``job`` (str): Job name
        - ``events`` (list): Events with fields: ``involved_object_kind``,
          ``involved_object_name``, ``reason``, ``message``, ``event_time``
        - ``total`` (int): Total event count
        - ``returned`` (int): Number of events included in the response
        - ``has_more`` (bool): Whether older events were omitted by ``limit``
    """
    name_err = validate_k8s_name(name)
    if name_err is not None:
        return name_err.model_dump()

    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    try:
        if limit < 1:
            return ToolError(
                error=f"limit must be >= 1, got {limit}",
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()
        limit = min(limit, MAX_EVENT_LIMIT)
        client = get_trainer_client_for_namespace(namespace)
        events = client.get_job_events(name=name)

        event_list = []
        # Events come oldest first; keep the most recent ones, which explain failures.
        for event in events[-limit:]:
            et = getattr(event, "event_time", None)
            if et is not None and hasattr(et, "isoformat"):
                event_time_str = et.isoformat()
            else:
                event_time_str = str(et) if et is not None else ""
            event_list.append(
                {
                    "involved_object_kind": getattr(event, "involved_object_kind", "") or "",
                    "involved_object_name": getattr(event, "involved_object_name", "") or "",
                    "reason": event.reason if hasattr(event, "reason") else "",
                    "message": event.message if hasattr(event, "message") else "",
                    "event_time": event_time_str,
                }
            )

        return ToolResponse(
            data={
                "job": name,
                "events": event_list,
                "total": len(events),
                "returned": len(event_list),
                "has_more": len(events) > limit,
            }
        ).model_dump()

    except Exception as e:
        if is_k8s_not_found(e):
            return ToolError(
                error=f"Training job '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
                hint="Use list_training_jobs to find available jobs",
                details=exception_details(e),
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            hint="Read trainer://guides/troubleshooting",
            details=exception_details(e),
        ).model_dump()


class _JobAlreadyComplete(Exception):
    """Raised from the status callback when the job finished without reaching a target."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


def _stop_when_complete(targets: set[str]) -> Callable[[Any], None]:
    """Status callback that ends the wait once the job is Complete and that is not a target.

    The SDK stops on its own for Failed. Without this, waiting for Running or
    Created on a job that has already finished polls until the timeout, and the
    caller is told to look for scheduling issues on a job that succeeded.
    """

    def _callback(job: Any) -> None:
        status = getattr(job, "status", None)
        if status == "Complete" and status not in targets:
            raise _JobAlreadyComplete(status)

    return _callback


def _normalize_target_statuses(target_statuses: list[str] | str) -> set[str] | ToolError:
    """Validate and normalize the supported wait targets before polling."""
    if isinstance(target_statuses, str):
        raw_statuses = [target_statuses]
    elif isinstance(target_statuses, list) and all(
        isinstance(status, str) for status in target_statuses
    ):
        raw_statuses = target_statuses
    else:
        return ToolError(
            error="target_statuses must be a string or a list of strings",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if not raw_statuses:
        return ToolError(
            error="target_statuses must contain at least one status",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    status_set = {_TARGET_STATUS_ALIASES.get(status, status) for status in raw_statuses}
    invalid_statuses = sorted(status_set - _VALID_TARGET_STATUSES)
    if invalid_statuses:
        return ToolError(
            error=f"Unsupported target status(es): {', '.join(invalid_statuses)}",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    return status_set


def wait_for_training(
    name: str,
    target_statuses: list[str] | str = "Complete",
    namespace: str | None = None,
    timeout_seconds: int = 600,
    polling_interval: int = 2,
) -> dict[str, Any]:
    """Wait for a job to reach one or more target statuses.

    Blocks until the job reaches any of the expected statuses, or times out.
    Timeouts preserve the last observed status and include best-effort pod diagnostics.

    Args:
        name: TrainJob name.
        target_statuses: Status string or list of status strings to wait for.
            Valid values: ``Complete``, ``Failed``, ``Running``, ``Created``.
            Pass a list to stop on the first match, e.g.
            ``["Complete", "Failed"]``. Defaults to ``"Complete"``.
        namespace: K8s namespace. Uses default from kubeconfig when omitted.
        timeout_seconds: Maximum wait time in seconds. Defaults to 600 (10 min).
        polling_interval: Polling interval in seconds. Defaults to 2.

    Returns:
        dict: Response containing:

        - ``job`` (str): Job name
        - ``status`` (str): Final job status
        - ``reached`` (bool): Whether a target status was reached
        - ``message`` (str): Status message or timeout notice

        Returns early with ``reached=False`` when the job is already ``Complete``
        or ``Failed`` and that status is not in ``target_statuses``: the job will
        never reach the target, so there is nothing left to wait for.
    """
    name_err = validate_k8s_name(name)
    if name_err is not None:
        return name_err.model_dump()

    ns_err = check_namespace_allowed(namespace)
    if ns_err is not None:
        return ns_err.model_dump()

    status_set = _normalize_target_statuses(target_statuses)
    if isinstance(status_set, ToolError):
        return status_set.model_dump()

    last_status = "Unknown"
    stop_when_complete = _stop_when_complete(status_set)

    def observe(job: Any) -> None:
        nonlocal last_status
        last_status = get_training_job_status(job, namespace)
        job.status = last_status
        stop_when_complete(job)

    try:
        if timeout_seconds < 1:
            return ToolError(
                error=f"timeout_seconds must be >= 1, got {timeout_seconds}",
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()
        if polling_interval < MIN_POLLING_INTERVAL:
            return ToolError(
                error=f"polling_interval must be >= {MIN_POLLING_INTERVAL}, got {polling_interval}",
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()
        timeout_seconds = min(timeout_seconds, MAX_WAIT_TIMEOUT)
        polling_interval = max(polling_interval, MIN_POLLING_INTERVAL)
        if polling_interval >= timeout_seconds:
            return ToolError(
                error=f"polling_interval must be strictly less than timeout_seconds, got polling_interval={polling_interval}, timeout_seconds={timeout_seconds}",
                error_code=ErrorCode.VALIDATION_ERROR,
            ).model_dump()
        client = get_trainer_client_for_namespace(namespace)

        job = client.wait_for_job_status(
            name=name,
            status=status_set,
            timeout=timeout_seconds,
            polling_interval=polling_interval,
            callbacks=[observe],
        )

        final_status = job.status if hasattr(job, "status") else "Unknown"
        return ToolResponse(
            data={
                "job": name,
                "status": final_status,
                "reached": True,
                "message": f"Job reached '{final_status}'",
            }
        ).model_dump()

    except _JobAlreadyComplete as e:
        waiting_for = ", ".join(sorted(status_set))
        return ToolResponse(
            data={
                "job": name,
                "status": e.status,
                "reached": False,
                "message": f"Job is already '{e.status}' and will not reach '{waiting_for}'",
                "hint": "Use get_training_logs to read its output",
            }
        ).model_dump()
    except TimeoutError:
        diagnostics = get_training_pod_diagnostics(name, namespace)
        if diagnostics.get("blocking_reasons"):
            hint = "Pods report blocking_reasons; resolve them or check get_training_events"
        elif last_status == "Running":
            hint = (
                "Job is still running; call wait_for_training again "
                "or follow progress with get_training_logs"
            )
        else:
            hint = "Use get_training_events to check for scheduling issues"
        return ToolResponse(
            data={
                "job": name,
                "status": last_status,
                "reached": False,
                "message": f"Timeout after {timeout_seconds}s",
                "hint": hint,
                **diagnostics,
            }
        ).model_dump()
    except Exception as e:
        if isinstance(e, RuntimeError) and str(e) == f"TrainJob {name} is Failed":
            return ToolResponse(
                data={
                    "job": name,
                    "status": "Failed",
                    "reached": False,
                    "message": str(e),
                    "hint": "Use get_training_logs to check error output or get_training_events for scheduling issues",
                }
            ).model_dump()
        if is_k8s_not_found(e):
            return ToolError(
                error=f"Training job '{name}' not found",
                error_code=ErrorCode.RESOURCE_NOT_FOUND,
                hint="Use list_training_jobs to find available jobs",
                details=exception_details(e),
            ).model_dump()
        return ToolError(
            error=str(e),
            error_code=ErrorCode.PERMISSION_DENIED if is_k8s_forbidden(e) else ErrorCode.SDK_ERROR,
            hint="Read trainer://guides/troubleshooting",
            details=exception_details(e),
        ).model_dump()
