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

"""E2E tests for HTTP bearer auth and persona enforcement on the runtime image.

The persona is fixed when the server starts, so each persona needs its own server. CI
redeploys the image once per persona and runs this module with
``KUBEFLOW_MCP_E2E_PERSONA`` set to the persona the server was started with. Auth
failures (HTTP 401, no MCP session) are kept apart from persona denials (valid token,
tool not offered) so a regression in one cannot be mistaken for the other.

Requires ``KUBEFLOW_MCP_E2E=true``, ``KUBEFLOW_MCP_E2E_URL`` and
``KUBEFLOW_MCP_E2E_TOKEN``.
"""

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import httpx
import pytest
from kubernetes.client.rest import ApiException
from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared.exceptions import MCPError

from kubeflow_mcp.common.utils import (
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    get_custom_objects_api,
)
from tests.e2e.test_kubernetes_e2e import (
    NOOP_TRAIN_SCRIPT,
    _call_tool,
    _get_custom_runtime_name,
)

URL = os.getenv("KUBEFLOW_MCP_E2E_URL")
TOKEN = os.getenv("KUBEFLOW_MCP_E2E_TOKEN")
PERSONA = os.getenv("KUBEFLOW_MCP_E2E_PERSONA")

pytestmark = [
    pytest.mark.skipif(
        os.getenv("KUBEFLOW_MCP_E2E") != "true",
        reason="KUBEFLOW_MCP_E2E=true environment variable not set",
    ),
    pytest.mark.skipif(
        not (URL and TOKEN),
        reason="HTTP auth tests need KUBEFLOW_MCP_E2E_URL and KUBEFLOW_MCP_E2E_TOKEN",
    ),
]

NAMESPACE = "default"
TRAINJOB = {"group": "trainer.kubeflow.org", "version": "v1alpha1", "plural": "trainjobs"}
DELETE_TIMEOUT_S = 60
# Marks a TrainJob created by one run of this module, directly or through the server,
# so cleanup never deletes an object it did not create, such as another workload
# that already had the name.
RUN_ANNOTATION = "kubeflow-mcp-e2e/run-id"


@pytest.fixture
async def mcp_session() -> AsyncGenerator[ClientSession, None]:
    """Authenticated Streamable HTTP session.

    Not the shared fixture from test_kubernetes_e2e: the root conftest strips
    KUBEFLOW_MCP_* variables before every test, so it would fall back to a local stdio
    server. URL and token are read once at import instead. The session lives in its own
    task so anyio cancel scopes are entered and exited in the same task.
    """
    assert URL is not None
    session_future: asyncio.Future[ClientSession] = asyncio.Future()
    stop_event = asyncio.Event()

    async def run() -> None:
        try:
            async with (
                create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"}) as client,
                streamable_http_client(URL, http_client=client) as (read, write, *_),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                session_future.set_result(session)
                await stop_event.wait()
        except Exception as exc:
            if not session_future.done():
                session_future.set_exception(exc)
            else:
                raise

    task = asyncio.create_task(run())
    try:
        yield await session_future
    finally:
        stop_event.set()
        await asyncio.gather(task, return_exceptions=True)


_READONLY_ALLOWED = {"list_training_jobs", "get_cluster_resources", "list_runtimes"}
_DS_ALLOWED = _READONLY_ALLOWED | {"run_custom_training", "delete_training_job", "fine_tune"}
_MLE_ALLOWED = _DS_ALLOWED | {"run_container_training", "update_training_job", "inspect_crd"}

# Representative tools each persona may and may not be offered. Derived from
# kubeflow_mcp/core/policy.py, but spelled out so a policy change fails here loudly.
ALLOWED: dict[str, set[str]] = {
    "readonly": _READONLY_ALLOWED,
    "data-scientist": _DS_ALLOWED,
    "ml-engineer": _MLE_ALLOWED,
    "platform-admin": _MLE_ALLOWED | {"delete_runtime"},
}
DENIED: dict[str, set[str]] = {
    "readonly": {"fine_tune", "run_custom_training", "delete_training_job", "delete_runtime"},
    "data-scientist": {"run_container_training", "update_training_job", "delete_runtime"},
    "ml-engineer": {"delete_runtime"},
    "platform-admin": set(),
}


def _initialize_request() -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "e2e-auth", "version": "0"},
        },
    }


def _post_initialize(headers: dict[str, str]) -> httpx.Response:
    assert URL is not None
    return httpx.post(
        URL,
        json=_initialize_request(),
        headers={"Accept": "application/json, text/event-stream", **headers},
        timeout=30,
    )


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-token"),
        pytest.param({"Authorization": "Bearer not-the-real-token"}, id="invalid-token"),
        pytest.param({"Authorization": "Basic Zm9vOmJhcg=="}, id="wrong-scheme"),
    ],
)
def test_http_rejects_missing_or_invalid_credentials(headers: dict[str, str]) -> None:
    resp = _post_initialize(headers)
    assert resp.status_code == 401, resp.text
    assert "mcp-session-id" not in resp.headers


def test_http_accepts_valid_token() -> None:
    resp = _post_initialize({"Authorization": f"Bearer {TOKEN}"})
    assert resp.status_code == 200, resp.text


@pytest.fixture
def persona() -> str:
    if PERSONA not in ALLOWED:
        pytest.skip(f"KUBEFLOW_MCP_E2E_PERSONA must be one of {sorted(ALLOWED)}, got {PERSONA!r}")
    assert PERSONA is not None
    return PERSONA


async def _denied(session: ClientSession, tool: str, args: dict[str, Any]) -> None:
    """Assert the server refuses ``tool`` because the persona does not offer it.

    Tools outside the persona are never registered, so the server answers with
    ``Unknown tool: '<name>'``. Any other error, such as a validation or cluster
    failure, is not a persona denial and fails the test.
    """
    expected = f"Unknown tool: '{tool}'"
    try:
        resp = await session.call_tool(tool, arguments=args)
    except MCPError as exc:
        assert expected in str(exc), f"{tool} failed, but not with a persona denial: {exc}"
        return
    text = " ".join(getattr(c, "text", "") for c in resp.content)
    assert resp.is_error, f"{tool} was not denied: {text}"
    assert expected in text, f"{tool} failed, but not with a persona denial: {text}"


async def _runtime(session: ClientSession) -> str:
    """Torch runtime for the mutation tests; its absence is a failure here, not a skip.

    The shared helper skips so that test_kubernetes_e2e can run on clusters without a
    torch runtime. In this module a skip would let a persona check pass unexercised.
    """
    try:
        return await _get_custom_runtime_name(session)
    except pytest.skip.Exception as exc:
        pytest.fail(f"persona mutation tests need a torch- runtime: {exc}")


async def _job_exists(session: ClientSession, name: str) -> bool:
    """Look the job up by name through the server.

    A name lookup, not ``list_training_jobs``: the listing is capped (50 by default),
    so a job missing from it may still exist.
    """
    data = await _call_tool(session, "get_training_job", {"name": name, "namespace": NAMESPACE})
    if data.get("success") is True:
        return True
    assert data.get("error_code") == "RESOURCE_NOT_FOUND", json.dumps(data)
    return False


async def _delete_job(session: ClientSession, name: str) -> None:
    """Delete a job the test created and wait until the server no longer finds it."""
    data = await _call_tool(
        session,
        "delete_training_job",
        {"name": name, "namespace": NAMESPACE, "confirmed": True},
    )
    assert data["success"] is True, json.dumps(data)
    for _ in range(DELETE_TIMEOUT_S):
        if not await _job_exists(session, name):
            return
        await asyncio.sleep(1)
    pytest.fail(f"TrainJob {name} still exists {DELETE_TIMEOUT_S}s after deletion")


def _create_trainjob(name: str, runtime: str, run_id: str) -> dict[str, Any]:
    """Create a suspended, MCP-labelled TrainJob directly, bypassing the server.

    Personas that may not create jobs still need an existing job to aim a denied
    update or delete at. The MCP label rules out an ownership refusal, so only the
    persona can be what stops the call. Suspended, so no pods are scheduled.
    ``run_id`` is stored in an annotation so cleanup can tell this object apart from
    one it did not create.
    """
    body = {
        "apiVersion": f"{TRAINJOB['group']}/{TRAINJOB['version']}",
        "kind": "TrainJob",
        "metadata": {
            "name": name,
            "labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE},
            "annotations": {RUN_ANNOTATION: run_id},
        },
        "spec": {"runtimeRef": {"name": runtime}, "suspend": True},
    }
    return get_custom_objects_api().create_namespaced_custom_object(
        namespace=NAMESPACE, body=body, **TRAINJOB
    )


def _get_trainjob(name: str) -> dict[str, Any]:
    return get_custom_objects_api().get_namespaced_custom_object(
        namespace=NAMESPACE, name=name, **TRAINJOB
    )


def _delete_own_trainjob(name: str, run_id: str) -> None:
    """Delete ``name`` only if it is the object this run created.

    Covers a create that committed but timed out on the client, without deleting a
    job that already had the name (create returned 409) or that replaced ours. The
    UID precondition makes the delete fail rather than hit a different object.
    """
    try:
        obj = _get_trainjob(name)
    except ApiException as exc:
        if exc.status == 404:
            return
        raise
    meta = obj.get("metadata", {})
    if (meta.get("annotations") or {}).get(RUN_ANNOTATION) != run_id:
        return
    try:
        get_custom_objects_api().delete_namespaced_custom_object(
            namespace=NAMESPACE,
            name=name,
            body={"preconditions": {"uid": meta["uid"]}},
            **TRAINJOB,
        )
    except ApiException as exc:
        if exc.status not in (404, 409):
            raise


@contextlib.contextmanager
def _cleanup_own_trainjob(name: str, run_id: str) -> Iterator[None]:
    """Run ``_delete_own_trainjob`` when the block exits, without masking a failure.

    If the block already failed, a cleanup error (a 503, say) is suppressed so the
    test reports the original failure. After a passing block, cleanup errors still
    fail the test.
    """
    try:
        yield
    except BaseException:
        with contextlib.suppress(Exception):
            _delete_own_trainjob(name, run_id)
        raise
    _delete_own_trainjob(name, run_id)


@pytest.mark.asyncio
async def test_persona_tool_list(mcp_session: ClientSession, persona: str) -> None:
    offered = {t.name for t in (await mcp_session.list_tools()).tools}
    assert ALLOWED[persona] <= offered, f"{persona} missing {ALLOWED[persona] - offered}"
    assert not (DENIED[persona] & offered), f"{persona} offered {DENIED[persona] & offered}"


@pytest.mark.asyncio
async def test_persona_denied_mutation_changes_nothing(
    mcp_session: ClientSession,
    persona: str,
) -> None:
    """A denied mutating call, even with confirmed=True, must not create a TrainJob."""
    denied = sorted(DENIED[persona] & {"run_custom_training", "run_container_training"})
    if not denied:
        pytest.skip(f"{persona} is allowed every mutating training tool")
    runtime = await _runtime(mcp_session)

    for tool in denied:
        name = f"e2e-denied-{uuid.uuid4().hex[:6]}"
        run_id = uuid.uuid4().hex
        # The run_id annotation lets cleanup remove the job if the server wrongly
        # accepts the call, without touching an unrelated job that has the name.
        args: dict[str, Any] = {
            "name": name,
            "namespace": NAMESPACE,
            "confirmed": True,
            "annotations": {RUN_ANNOTATION: run_id},
        }
        if tool == "run_custom_training":
            args |= {"script": NOOP_TRAIN_SCRIPT, "runtime": runtime, "gpu_per_node": 0}
        else:
            args |= {"image": "busybox:1.36", "runtime": runtime, "gpu_per_node": 0}
        with _cleanup_own_trainjob(name, run_id):
            await _denied(mcp_session, tool, args)
            assert not await _job_exists(mcp_session, name), f"denied {tool} created {name}"


@pytest.mark.asyncio
async def test_persona_denied_lifecycle_leaves_job_unchanged(
    mcp_session: ClientSession,
    persona: str,
) -> None:
    """A denied update or delete, even with confirmed=True, must leave an existing job as is."""
    denied = sorted(DENIED[persona] & {"update_training_job", "delete_training_job"})
    if not denied:
        pytest.skip(f"{persona} is allowed to update and delete training jobs")
    runtime = await _runtime(mcp_session)
    name = f"e2e-keep-{uuid.uuid4().hex[:6]}"
    run_id = uuid.uuid4().hex
    with _cleanup_own_trainjob(name, run_id):
        # Inside the block: a create that commits but times out client-side is still
        # cleaned up. Cleanup only removes the object carrying this run's run_id.
        _create_trainjob(name, runtime, run_id)
        # The job is created through the runner's kubeconfig. Requiring the server to
        # find it proves both point at the same cluster, so the denial below was
        # issued against a job the server could otherwise have changed.
        assert await _job_exists(mcp_session, name), (
            f"MCP server does not see {name}: KUBEFLOW_MCP_E2E_URL and the kubeconfig "
            "must target the same cluster"
        )
        before = _get_trainjob(name)["spec"]
        for tool in denied:
            args: dict[str, Any] = {"name": name, "namespace": NAMESPACE, "confirmed": True}
            if tool == "update_training_job":
                args["action"] = "resume"
            await _denied(mcp_session, tool, args)
            after = _get_trainjob(name)
            assert "deletionTimestamp" not in after["metadata"], f"{tool} deleted {name}"
            assert after["spec"] == before, f"{tool} changed {name}"


@pytest.mark.asyncio
async def test_persona_allowed_mutation_executes(
    mcp_session: ClientSession,
    persona: str,
) -> None:
    """Counterpart to the denial test: a permitted persona really creates the job."""
    if "run_custom_training" not in ALLOWED[persona] or persona == "readonly":
        pytest.skip(f"{persona} may not run training")
    runtime = await _runtime(mcp_session)
    name = f"e2e-allowed-{uuid.uuid4().hex[:6]}"
    run_id = uuid.uuid4().hex
    try:
        data = await _call_tool(
            mcp_session,
            "run_custom_training",
            {
                "script": NOOP_TRAIN_SCRIPT,
                "runtime": runtime,
                "name": name,
                "namespace": NAMESPACE,
                "gpu_per_node": 0,
                "confirmed": True,
                "annotations": {RUN_ANNOTATION: run_id},
            },
        )
        assert data["success"] is True, json.dumps(data)
        assert await _job_exists(mcp_session, name)
    except BaseException:
        # The server may have created the job even if its response was lost, and
        # after a failed submit the name may belong to another workload. Delete only
        # the object carrying this run's run_id. Best effort, so a cleanup error
        # cannot hide the failure that got us here.
        with contextlib.suppress(Exception):
            _delete_own_trainjob(name, run_id)
        raise
    await _delete_job(mcp_session, name)
