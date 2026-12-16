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

"""SDK client factories with caching and timeout configuration.

Mirrors kubeflow SDK's client structure:
- TrainerClient from kubeflow.trainer
- OptimizerClient from kubeflow.optimizer
"""

import logging
import os
import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

# Import at module level to avoid import deadlocks when tools are called rapidly
from kubeflow.trainer import TrainerClient

if TYPE_CHECKING:
    from kubernetes import client as k8s_client

logger = logging.getLogger(__name__)

K8S_TIMEOUT = 5

# Writes that go through admission webhooks need a longer budget than reads.
# Katib registers a mutating and a validating webhook, each with its own 10s
# timeout, so a create can legitimately outlive K8S_TIMEOUT while the API server
# is still waiting on them. Timing out first turns a diagnosable admission
# failure into an opaque "read timed out", so writes get their own bound.
K8S_WRITE_TIMEOUT = 30


@lru_cache(maxsize=1)
def _get_api_client() -> "k8s_client.ApiClient":
    """Create and cache a single ApiClient with strict timeouts.

    Cached so all higher-level API objects share one connection pool.
    Call ``reset_clients()`` to force re-creation (e.g. after kubeconfig change).
    """
    from kubernetes import client, config

    # Not config.load_config(): it print()s its in-cluster fallback notice to
    # stdout, the MCP wire under the stdio transport. KUBECONFIG is read here
    # rather than via config.KUBE_CONFIG_DEFAULT_LOCATION, which is fixed at
    # import time and treats a path list or an empty value as missing.
    paths = os.getenv("KUBECONFIG") or "~/.kube/config"
    if any(os.path.exists(os.path.expanduser(p)) for p in paths.split(os.pathsep) if p):
        config.load_kube_config(config_file=paths)
    else:
        logger.info("No kubeconfig at %s, using in-cluster config", paths)
        config.load_incluster_config()
    configuration = client.Configuration.get_default_copy()
    configuration.retries = 1
    configuration.socket_options = None  # rely on OS defaults
    configuration.connect_timeout = K8S_TIMEOUT
    configuration.read_timeout = K8S_TIMEOUT
    return client.ApiClient(configuration)


def get_core_v1_api() -> "k8s_client.CoreV1Api":
    """Get CoreV1Api backed by the shared, timeout-configured ApiClient."""
    from kubernetes import client

    return client.CoreV1Api(_get_api_client())


def get_version_api() -> "k8s_client.VersionApi":
    """Get VersionApi backed by the shared, timeout-configured ApiClient."""
    from kubernetes import client

    return client.VersionApi(_get_api_client())


def get_custom_objects_api() -> "k8s_client.CustomObjectsApi":
    """Get CustomObjectsApi backed by the shared, timeout-configured ApiClient."""
    from kubernetes import client

    return client.CustomObjectsApi(_get_api_client())


def get_apiextensions_api() -> "k8s_client.ApiextensionsV1Api":
    """Get ApiextensionsV1Api backed by the shared, timeout-configured ApiClient."""
    from kubernetes import client

    return client.ApiextensionsV1Api(_get_api_client())


def get_trainer_effective_namespace(namespace: str | None = None) -> str:
    """Namespace for TrainJob operations: explicit arg, then SDK backend, else ``default``.

    Aligns direct CustomObjects calls with :class:`TrainerClient` (Kubernetes backend).
    """
    if namespace:
        return namespace
    client = get_trainer_client()
    backend = client.backend
    ns = getattr(backend, "namespace", None)
    if ns is not None:
        return str(ns)
    return "default"


def get_trainer_custom_objects_api() -> "k8s_client.CustomObjectsApi":
    """CustomObjectsApi configured with the same kubeconfig as the MCP server.

    Always creates a fresh API instance from the shared :func:`_get_api_client`
    rather than extracting the SDK backend's internal client, which may hold
    stale connections or divergent auth configuration in long-running processes.
    """
    return get_custom_objects_api()


@lru_cache(maxsize=1)
def get_trainer_client() -> TrainerClient:
    """Get or create TrainerClient singleton.

    Uses default KubernetesBackendConfig with current kubeconfig context.
    """
    return TrainerClient()


_ns_client_cache: dict[str, Any] = {}
_ns_client_lock = threading.Lock()
_NS_CLIENT_CACHE_MAX = 64


def get_trainer_client_for_namespace(namespace: str | None = None) -> Any:
    """Return a TrainerClient targeting the given namespace.

    When *namespace* is ``None`` the shared singleton (default kubeconfig
    namespace) is returned.  When a namespace is explicitly provided a
    cached ``TrainerClient`` scoped to that namespace is returned.
    """
    if namespace is None:
        return get_trainer_client()
    with _ns_client_lock:
        if namespace in _ns_client_cache:
            return _ns_client_cache[namespace]
        from kubeflow.common.types import KubernetesBackendConfig

        client = TrainerClient(backend_config=KubernetesBackendConfig(namespace=namespace))
        if len(_ns_client_cache) >= _NS_CLIENT_CACHE_MAX:
            oldest = next(iter(_ns_client_cache))
            del _ns_client_cache[oldest]
        _ns_client_cache[namespace] = client
        return client


# Kubeflow Pipelines connection settings come only from the server environment, never
# from tool arguments, so an agent cannot point the server at another endpoint.
PIPELINES_URL_ENV = "KUBEFLOW_MCP_PIPELINES_URL"
PIPELINES_TOKEN_ENV = "KUBEFLOW_MCP_PIPELINES_TOKEN"
PIPELINES_NAMESPACE_ENV = "KUBEFLOW_MCP_PIPELINES_NAMESPACE"

# Kubeflow Semantic Operator settings come only from the server environment, never
# from tool arguments, so an agent cannot point the server at another endpoint or
# escalate its query-plane role.
SEMANTIC_SERVER_URL_ENV = "KUBEFLOW_MCP_SEMANTIC_SERVER_URL"
SEMANTIC_TOKEN_ENV = "KUBEFLOW_MCP_SEMANTIC_TOKEN"
SEMANTIC_USER_ENV = "KUBEFLOW_MCP_SEMANTIC_USER"
SEMANTIC_ROLE_ENV = "KUBEFLOW_MCP_SEMANTIC_ROLE"
SEMANTIC_NAMESPACE_ENV = "KUBEFLOW_MCP_SEMANTIC_NAMESPACE"

SEMANTIC_MODEL_GROUP = "semantic.ossie.io"
SEMANTIC_MODEL_VERSION = "v1alpha1"
SEMANTIC_MODEL_PLURAL = "semanticmodels"

_pipelines_client_cache: dict[str, Any] = {}
_pipelines_client_lock = threading.Lock()


_SA_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"


def get_default_kubeconfig_namespace() -> str:
    """Return the active context namespace from kubeconfig without loading TrainerClient.

    Resolution order:
    1. Active kubeconfig context namespace (honouring ``KUBECONFIG`` path lists).
    2. In-cluster ServiceAccount namespace file (``/var/run/secrets/.../namespace``).
    3. ``"default"`` when a valid kubeconfig exists but has no namespace field.

    Genuine config-resolution failures (missing/corrupt kubeconfig *and* not in-cluster)
    are raised so ``resolve_namespace()`` can fail closed.
    """
    from kubernetes import config

    # Honour KUBECONFIG path lists, matching _get_api_client().
    paths = os.getenv("KUBECONFIG") or "~/.kube/config"
    kubeconfig_found = any(
        os.path.exists(os.path.expanduser(p)) for p in paths.split(os.pathsep) if p
    )

    if kubeconfig_found:
        try:
            _, active_context = config.list_kube_config_contexts(config_file=paths)
            if active_context and "context" in active_context:
                ns = active_context["context"].get("namespace")
                if ns:
                    return str(ns)
            # Kubeconfig exists but has no namespace field → "default" is the kubectl
            # convention and safe when an allowlist is configured.
            return "default"
        except Exception:
            # Corrupt / unreadable kubeconfig: fall through to in-cluster check.
            pass

    # In-cluster: read the projected ServiceAccount namespace file.
    if os.path.isfile(_SA_NAMESPACE_PATH):
        try:
            with open(_SA_NAMESPACE_PATH) as fh:
                ns = fh.read().strip()
                if ns:
                    return ns
        except OSError:
            pass

    if kubeconfig_found:
        raise RuntimeError(
            "Cannot determine default namespace: kubeconfig is invalid and not running in-cluster"
        )

    # No kubeconfig, not in-cluster → let resolve_namespace() fail closed.
    raise RuntimeError(
        "Cannot determine default namespace: no kubeconfig found and not running in-cluster"
    )


def get_pipelines_effective_namespace(namespace: str | None = None) -> str:
    """Namespace for Kubeflow Pipelines calls.

    Explicit argument first, then ``KUBEFLOW_MCP_PIPELINES_NAMESPACE``, then the active
    kubeconfig default namespace (or ``default``).
    """
    if namespace:
        return namespace
    configured = os.environ.get(PIPELINES_NAMESPACE_ENV, "").strip()
    if configured:
        return configured
    return get_default_kubeconfig_namespace()


def get_pipelines_client(namespace: str) -> Any:
    """Return a ``PipelinesClient`` bound to *namespace*.

    The namespace is always passed explicitly, so the namespace a tool checks against
    policy is the one the SDK operates in. Requires the ``kubeflow[pipelines]`` extra;
    the import raises ``ImportError`` with install instructions when ``kfp`` is missing.
    """
    with _pipelines_client_lock:
        if namespace in _pipelines_client_cache:
            return _pipelines_client_cache[namespace]
        from kubeflow.pipelines import KubernetesBackendConfig, PipelinesClient

        config = KubernetesBackendConfig(
            base_url=os.environ.get(PIPELINES_URL_ENV) or None,
            user_token=os.environ.get(PIPELINES_TOKEN_ENV) or None,
            namespace=namespace,
        )
        client = PipelinesClient(backend_config=config)
        if len(_pipelines_client_cache) >= _NS_CLIENT_CACHE_MAX:
            oldest = next(iter(_pipelines_client_cache))
            del _pipelines_client_cache[oldest]
        _pipelines_client_cache[namespace] = client
        return client


MCP_MANAGED_LABEL = "kubeflow-mcp/managed-by"
MCP_MANAGED_VALUE = "mcp"
_TRAINJOB_GROUP = "trainer.kubeflow.org"
_TRAINJOB_VERSION = "v1alpha1"
_TRAINJOB_PLURAL = "trainjobs"


def get_training_pod_step(pod: Any) -> str | None:
    """Match the SDK's step names without grouping pods with incomplete labels."""
    from kubeflow.trainer.constants import constants

    labels = getattr(pod.metadata, "labels", None) or {}
    role = labels.get(constants.JOBSET_RJOB_NAME_LABEL)
    if role in (constants.LAUNCHER, constants.NODE):
        index = labels.get(constants.JOB_INDEX_LABEL)
        return f"{role}-{index}" if index is not None else None
    return role


def get_training_job_status(job: Any, namespace: str | None = None) -> str:
    """Recover running status when SDK 0.5 skips worker inference after resume."""
    status = getattr(job, "status", "Unknown")
    if status != "Created":
        return status
    workers = [step for step in getattr(job, "steps", []) if step.name.startswith("node-")]
    if not workers or len(workers) != getattr(job, "num_nodes", None):
        return status
    if any(step.status not in {"Running", "Succeeded"} for step in workers):
        return status
    try:
        raw = get_custom_objects_api().get_namespaced_custom_object(
            group=_TRAINJOB_GROUP,
            version=_TRAINJOB_VERSION,
            namespace=get_trainer_effective_namespace(namespace),
            plural=_TRAINJOB_PLURAL,
            name=job.name,
            _request_timeout=K8S_TIMEOUT,
        )
        conditions = raw.get("status", {}).get("conditions", [])
        for condition in conditions:
            if (
                condition.get("type") in {"Complete", "Failed"}
                and condition.get("status") == "True"
            ):
                return condition["type"]
        # A suspended job can still have terminating workers; don't call it running.
        suspended = raw.get("spec", {}).get("suspend", False) or any(
            c.get("type") == "Suspended" and c.get("status") == "True" for c in conditions
        )
        if not suspended:
            return "Running"
    except Exception:
        logger.debug("Could not reconcile SDK status for job %s", job.name, exc_info=True)
    return status


# Outcomes of an ownership check. "missing" is kept distinct from "unmanaged"
# because the two need opposite responses: a job that does not exist is a
# not-found, while collapsing it into "unmanaged" tells the caller to go fix
# permissions that were never the problem.
OWNERSHIP_MANAGED = "managed"
OWNERSHIP_UNMANAGED = "unmanaged"
OWNERSHIP_MISSING = "missing"


def get_trainer_ownership(name: str, namespace: str) -> str | None:
    """Classify a TrainJob for the MCP ownership gate.

    Returns:
        ``OWNERSHIP_MANAGED`` if the job carries the MCP ownership label,
        ``OWNERSHIP_UNMANAGED`` if it exists without the label,
        ``OWNERSHIP_MISSING`` if no such job exists, or
        ``None`` if the check could not be performed (other API errors).

    Permission errors propagate so the caller can report ``PERMISSION_DENIED``.
    """
    try:
        api = get_custom_objects_api()
        obj = api.get_namespaced_custom_object(
            group=_TRAINJOB_GROUP,
            version=_TRAINJOB_VERSION,
            namespace=namespace,
            plural=_TRAINJOB_PLURAL,
            name=name,
            _request_timeout=K8S_TIMEOUT,
        )
        labels = obj.get("metadata", {}).get("labels", {})
        managed = labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE
        return OWNERSHIP_MANAGED if managed else OWNERSHIP_UNMANAGED
    except Exception as e:
        from kubeflow_mcp.common.types import is_k8s_forbidden, is_k8s_not_found

        if is_k8s_forbidden(e):
            raise
        if is_k8s_not_found(e):
            return OWNERSHIP_MISSING
        return None


# =============================================================================
# Optimizer (Katib) namespace resolution
# =============================================================================


def get_optimizer_effective_namespace(namespace: str | None = None) -> str:
    """Namespace for Katib operations: the explicit argument, else the kubeconfig default.

    The optimizer tools call the Katib API directly, so the default comes from
    the kubeconfig (or in-cluster ServiceAccount) those calls already use,
    resolved locally. ``OptimizerClient`` is not built for it: its constructor
    also builds a Trainer backend that reads a ConfigMap with no request timeout,
    so an API server that accepts the connection and never answers would hang
    the call before any bounded Katib request is made.

    Raises:
        RuntimeError: No kubeconfig is found and the server is not in-cluster.
    """
    return namespace or get_default_kubeconfig_namespace()


# =============================================================================
# Semantic Operator namespace, server URL, and ownership helpers
# =============================================================================


def get_semantic_effective_namespace(namespace: str | None = None) -> str:
    """Namespace for Semantic Operator CRD operations.

    Explicit argument first, then ``KUBEFLOW_MCP_SEMANTIC_NAMESPACE``, then the
    active kubeconfig default namespace (or in-cluster ServiceAccount namespace).

    Raises:
        RuntimeError: No kubeconfig is found and the server is not in-cluster.
    """
    if namespace:
        return namespace
    configured = os.environ.get(SEMANTIC_NAMESPACE_ENV, "").strip()
    if configured:
        return configured
    return get_default_kubeconfig_namespace()


def get_semantic_server_url() -> str | None:
    """Return the configured Semantic Server REST base URL, or None.

    Only reads ``KUBEFLOW_MCP_SEMANTIC_SERVER_URL`` from the server environment
    and requires an ``http`` or ``https`` URL with a host and no embedded
    credentials, whitespace, query, or fragment.
    """
    from urllib.parse import urlparse

    raw = os.environ.get(SEMANTIC_SERVER_URL_ENV, "").strip()
    if not raw:
        return None
    if any(ch.isspace() for ch in raw):
        logger.warning(
            "Ignoring invalid %s (URL must not contain whitespace)",
            SEMANTIC_SERVER_URL_ENV,
        )
        return None
    try:
        parsed = urlparse(raw)
        _ = parsed.port
    except ValueError:
        logger.warning(
            "Ignoring invalid %s (malformed URL or port)",
            SEMANTIC_SERVER_URL_ENV,
        )
        return None
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        logger.warning(
            "Ignoring invalid %s (expected http/https base URL without credentials, query, or fragment)",
            SEMANTIC_SERVER_URL_ENV,
        )
        return None
    # Normalize the scheme to lowercase so downstream HTTPS checks match HTTPS:// URLs.
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def get_semantic_model_ownership(name: str, namespace: str) -> str:
    """Classify a ``SemanticModel`` CR for the MCP ownership gate.

    Returns:
        ``OWNERSHIP_MANAGED`` if the CR carries the MCP ownership label,
        ``OWNERSHIP_UNMANAGED`` if it exists without the label, or
        ``OWNERSHIP_MISSING`` if no such CR exists.

    Unexpected Kubernetes/network failures (including 401/403 and 5xx) propagate
    to the caller's error mapper so failures stay fail-closed and diagnostic.
    """
    try:
        api = get_custom_objects_api()
        obj = api.get_namespaced_custom_object(
            group=SEMANTIC_MODEL_GROUP,
            version=SEMANTIC_MODEL_VERSION,
            namespace=namespace,
            plural=SEMANTIC_MODEL_PLURAL,
            name=name,
            _request_timeout=K8S_TIMEOUT,
        )
        labels = (obj or {}).get("metadata", {}).get("labels", {}) or {}
        managed = labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE
        return OWNERSHIP_MANAGED if managed else OWNERSHIP_UNMANAGED
    except Exception as e:
        from kubeflow_mcp.common.types import is_k8s_not_found

        if is_k8s_not_found(e):
            return OWNERSHIP_MISSING
        raise


_SPARK_CONNECT_GROUP = "sparkoperator.k8s.io"
_SPARK_CONNECT_VERSION = "v1alpha1"
_SPARK_CONNECT_PLURAL = "sparkconnects"


SparkOwnership = Literal["managed", "unmanaged", "not_found", "forbidden", "unknown"]
SPARK_CREATION_LABEL = "kubeflow-mcp/creation-id"


def get_spark_session_created_by(
    name: str, namespace: str, creation_id: str
) -> dict[str, Any] | None:
    """Return the checked CR snapshot for this attempt; lookup failures propagate.

    Using this snapshot avoids a second read returning a different incarnation
    of the same session name after the ownership/provenance check.
    """
    obj = get_custom_objects_api().get_namespaced_custom_object(
        group=_SPARK_CONNECT_GROUP,
        version=_SPARK_CONNECT_VERSION,
        namespace=namespace,
        plural=_SPARK_CONNECT_PLURAL,
        name=name,
        _request_timeout=K8S_TIMEOUT,
    )
    metadata = (obj or {}).get("metadata", {})
    labels = metadata.get("labels", {}) or {}
    if (
        metadata.get("name") == name
        and metadata.get("namespace") == namespace
        and labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE
        and labels.get(SPARK_CREATION_LABEL) == creation_id
    ):
        return obj
    return None


def get_spark_session_ownership(name: str, namespace: str) -> SparkOwnership:
    """Classify a SparkConnect session by MCP ownership.

    Unlike :func:`is_mcp_managed` (which collapses a missing TrainJob into
    "unmanaged"), this distinguishes absence from lack of ownership, because
    ``docs/CONVENTIONS.md`` requires distinct error codes for the two cases:
    ``RESOURCE_NOT_FOUND`` for a missing resource, ``VALIDATION_ERROR`` for one
    that exists but was not created by MCP.

    Returns:
        ``"managed"``: session carries the MCP ownership label.
        ``"unmanaged"``: session exists but lacks the label.
        ``"not_found"``: no such session in *namespace*.
        ``"forbidden"``: the caller may not read the session (401/403).
        ``"unknown"``: the check could not be performed (any other API error).
    """
    try:
        api = get_custom_objects_api()
        obj = api.get_namespaced_custom_object(
            group=_SPARK_CONNECT_GROUP,
            version=_SPARK_CONNECT_VERSION,
            namespace=namespace,
            plural=_SPARK_CONNECT_PLURAL,
            name=name,
            _request_timeout=K8S_TIMEOUT,
        )
    except Exception as e:
        from kubeflow_mcp.common.types import is_k8s_forbidden, is_k8s_not_found

        if is_k8s_not_found(e):
            return "not_found"
        if is_k8s_forbidden(e):
            return "forbidden"
        return "unknown"

    labels = (obj or {}).get("metadata", {}).get("labels", {}) or {}
    if labels.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE:
        return "managed"
    return "unmanaged"


# ─── Spark client factories ────────────────────────────────────────────────
# SparkClient lives behind the optional ``kubeflow[spark]`` extra (it pulls in
# pyspark). Import it lazily so the rest of the server — and the spark module's
# metadata — load even when the extra is not installed.

_SPARK_EXTRA_HINT = (
    "SparkClient requires the Spark extra. Install it with: pip install 'kubeflow[spark]' "
    "(or 'kubeflow-mcp[spark]')."
)


def _import_spark_client() -> Any:
    """Import ``kubeflow.spark.SparkClient`` or raise a friendly ImportError."""
    try:
        from kubeflow.spark import SparkClient
    except ImportError as e:  # pragma: no cover - exercised via friendly-message test
        raise ImportError(_SPARK_EXTRA_HINT) from e
    return SparkClient


@lru_cache(maxsize=1)
def get_spark_client() -> Any:
    """Get or create the SparkClient singleton (default kubeconfig namespace)."""
    spark_client_cls = _import_spark_client()
    return spark_client_cls()


_spark_ns_client_cache: dict[str, Any] = {}
_spark_ns_client_lock = threading.Lock()


def get_spark_effective_namespace(namespace: str | None = None) -> str:
    """Namespace for SparkConnect operations: explicit arg, else the resolved default.

    The single resolver for the spark module. Every spark caller — the client
    factory and the ownership guard alike — must go through this, so the
    namespace a request is *policy-checked* against can never drift from the one
    it *operates* in. Currently delegates to :func:`get_trainer_effective_namespace`
    (both clients share the Kubernetes backend's notion of the default); keeping
    one function means a future spark-specific default cannot desynchronise the
    two call sites.
    """
    return get_trainer_effective_namespace(namespace)


def get_spark_client_for_namespace(namespace: str | None = None) -> Any:
    """Return a SparkClient targeting the given namespace.

    When *namespace* is ``None`` the effective default is resolved via
    :func:`get_spark_effective_namespace` and the client is scoped to it, so the
    namespace a request is *policy-checked* against always matches the one the
    SparkClient actually *operates* in — closing a potential namespace-allowlist
    bypass where the SDK's own default could diverge from the checked namespace.
    Falls back to the unscoped singleton only if resolution fails.
    """
    if namespace is None:
        try:
            namespace = get_spark_effective_namespace(None)
        except Exception:
            return get_spark_client()
    with _spark_ns_client_lock:
        if namespace in _spark_ns_client_cache:
            return _spark_ns_client_cache[namespace]
        spark_client_cls = _import_spark_client()
        from kubeflow.common.types import KubernetesBackendConfig

        client = spark_client_cls(backend_config=KubernetesBackendConfig(namespace=namespace))
        if len(_spark_ns_client_cache) >= _NS_CLIENT_CACHE_MAX:
            oldest = next(iter(_spark_ns_client_cache))
            del _spark_ns_client_cache[oldest]
        _spark_ns_client_cache[namespace] = client
        return client


def reset_clients() -> None:
    """Reset all cached clients (for testing or kubeconfig rotation)."""
    get_trainer_client.cache_clear()
    get_spark_client.cache_clear()
    _get_api_client.cache_clear()
    with _ns_client_lock:
        _ns_client_cache.clear()
    with _spark_ns_client_lock:
        _spark_ns_client_cache.clear()
    with _pipelines_client_lock:
        _pipelines_client_cache.clear()
