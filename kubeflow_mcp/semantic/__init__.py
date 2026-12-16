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

"""Semantic Operator client module — MCP tools for Kubeflow Semantic Operator.

Manages ``SemanticModel`` custom resources (``semantic.ossie.io/v1alpha1``) through
the Kubernetes API (discovery, drift monitoring, events, create/update/delete) and
optionally bridges the Semantic Server REST API for metric discovery, SQL dry-run,
and governed metric queries when ``KUBEFLOW_MCP_SEMANTIC_SERVER_URL`` is configured.
"""

from kubeflow_mcp.semantic.api.discovery import get_semantic_model, list_semantic_models
from kubeflow_mcp.semantic.api.lifecycle import (
    create_semantic_model,
    delete_semantic_model,
    update_semantic_model,
)
from kubeflow_mcp.semantic.api.monitoring import (
    check_semantic_drift,
    get_semantic_model_events,
)
from kubeflow_mcp.semantic.api.query import (
    list_semantic_dimensions,
    list_semantic_metrics,
    preview_semantic_sql,
    query_semantic_metric,
)

MODULE_INFO = {
    "name": "semantic",
    "description": "Kubeflow Semantic Operator: SemanticModel CRDs, drift checks, and governed queries",
    "sdk_client": "kubernetes.client.CustomObjectsApi (semantic.ossie.io/v1alpha1)",
    "status": "implemented",
}

TOOLS = [
    list_semantic_models,
    get_semantic_model,
    check_semantic_drift,
    get_semantic_model_events,
    create_semantic_model,
    update_semantic_model,
    delete_semantic_model,
    list_semantic_metrics,
    list_semantic_dimensions,
    preview_semantic_sql,
    query_semantic_metric,
]

# ─── Tool metadata (owned by this client module) ───────────────────────────

CLIENT_TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_semantic_models": (
        "List SemanticModel resources in a namespace with validation, publish, view, and drift status."
    ),
    "get_semantic_model": (
        "Get full details of a SemanticModel (datasets, metrics, dimensions, governance, views, "
        "table bindings, and conditions)."
    ),
    "check_semantic_drift": (
        "Check one or all SemanticModel resources for physical schema drift, validation failures, "
        "or view errors."
    ),
    "get_semantic_model_events": (
        "Get Kubernetes events for a SemanticModel resource to debug reconciliation issues."
    ),
    "create_semantic_model": (
        "Create a SemanticModel CR (semantic.ossie.io/v1alpha1). Preview first (confirmed=False), "
        "then set confirmed=True to apply."
    ),
    "update_semantic_model": (
        "[DESTRUCTIVE] Update an existing SemanticModel CR (replacing views drops removed "
        "SQL views in the warehouse; replacing governance alters access policy). Non-admin "
        "personas may only update MCP-managed models. Preview first (confirmed=False), "
        "then set confirmed=True."
    ),
    "delete_semantic_model": (
        "[DESTRUCTIVE] Permanently delete a SemanticModel CR and its published ConfigMap and "
        "owned views. Preview first (confirmed=False), then set confirmed=True."
    ),
    "list_semantic_metrics": (
        "List certified metrics, descriptions, synonyms, and usage instructions for a model "
        "(requires KUBEFLOW_MCP_SEMANTIC_SERVER_URL)."
    ),
    "list_semantic_dimensions": (
        "List declared group-by dimensions and time dimensions for a model "
        "(requires KUBEFLOW_MCP_SEMANTIC_SERVER_URL)."
    ),
    "preview_semantic_sql": (
        "Dry-run compile a semantic request into deterministic governed SQL without executing it "
        "(requires KUBEFLOW_MCP_SEMANTIC_SERVER_URL)."
    ),
    "query_semantic_metric": (
        "Execute a governed metric query and return bounded rows with SQL provenance "
        "(requires KUBEFLOW_MCP_SEMANTIC_SERVER_URL)."
    ),
}

_READ = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": True,
}

CLIENT_TOOL_ANNOTATIONS: dict[str, dict] = {
    "list_semantic_models": {
        "title": "List Semantic Models",
        **_READ,
        "tags": ["semantic_discovery", "semantic", "models"],
    },
    "get_semantic_model": {
        "title": "Get Semantic Model",
        **_READ,
        "tags": ["semantic_discovery", "semantic", "models"],
    },
    "check_semantic_drift": {
        "title": "Check Semantic Drift",
        **_READ,
        "tags": ["semantic_monitoring", "semantic", "drift"],
    },
    "get_semantic_model_events": {
        "title": "Get Semantic Model Events",
        **_READ,
        "tags": ["semantic_monitoring", "semantic", "events", "debug"],
    },
    "create_semantic_model": {
        "title": "Create Semantic Model",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
        "tags": ["semantic_lifecycle", "semantic", "models", "create"],
    },
    "update_semantic_model": {
        "title": "Update Semantic Model",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["semantic_lifecycle", "semantic", "models", "update"],
    },
    "delete_semantic_model": {
        "title": "Delete Semantic Model",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["semantic_lifecycle", "semantic", "models", "delete"],
    },
    "list_semantic_metrics": {
        "title": "List Semantic Metrics",
        **_READ,
        "tags": ["semantic_query", "semantic", "metrics"],
    },
    "list_semantic_dimensions": {
        "title": "List Semantic Dimensions",
        **_READ,
        "tags": ["semantic_query", "semantic", "dimensions"],
    },
    "preview_semantic_sql": {
        "title": "Preview Semantic SQL",
        **_READ,
        "tags": ["semantic_query", "semantic", "sql", "dry-run"],
    },
    "query_semantic_metric": {
        "title": "Query Semantic Metric",
        **_READ,
        "tags": ["semantic_query", "semantic", "query"],
    },
}

# ─── Resources (owned by this client module) ───────────────────────────────

CLIENT_RESOURCES: dict[str, tuple[str, str]] = {
    "semantic://guides/workflow-patterns": (
        "resources/workflow-patterns.md",
        "Inspect SemanticModels, check drift, preview governed SQL, and query certified metrics.",
    ),
    "semantic://guides/model-authoring": (
        "resources/model-authoring.md",
        "Apache Ossie SemanticModel CRD structure, operator extensions, and authoring rules.",
    ),
    "semantic://guides/troubleshooting": (
        "resources/troubleshooting.md",
        "Error-to-fix table for SemanticModel drift, validation, views, and Semantic Server queries.",
    ),
}

# ─── Instruction sections (full tier; compact/minimal auto-derived) ────────

PHASE_TO_SECTION: dict[str, str | None] = {
    "semantic_discovery": "semantic_monitoring",
    "semantic_monitoring": "semantic_monitoring",
    "semantic_lifecycle": "semantic_lifecycle",
    "semantic_query": "semantic_query",
}

SECTION_ORDER: list[str] = [
    "semantic_monitoring",
    "semantic_lifecycle",
    "semantic_query",
]

INSTRUCTION_SECTIONS: dict[str, dict[str, str]] = {
    "semantic_monitoring": {
        "full": """\
KUBEFLOW SEMANTIC OPERATOR (CONTROL PLANE):
- list_semantic_models(status=...) -> discover SemanticModel CRs and health (ready, drifted, invalid, pending)
- get_semantic_model(name) -> datasets, metrics, governance summary, views, table bindings, conditions
- check_semantic_drift(name=...) -> pinpoint DriftDetected bindings and failing reconciliation conditions
- get_semantic_model_events(name) -> K8s events from the Semantic Operator reconciler
- Read semantic://guides/troubleshooting for drift and validation error fixes""",
    },
    "semantic_lifecycle": {
        "full": """\
SEMANTIC MODEL LIFECYCLE:
- create_semantic_model(name, connection, ossie, ...) -> ALWAYS preview first (confirmed=False), then confirmed=True
- Keep operator extensions (governance, views, joins, metric_constraints) outside the ossie block
- update_semantic_model(name, ...) / delete_semantic_model(name) -> preview first; non-admins may only mutate MCP-managed models
- Read semantic://guides/model-authoring before authoring a SemanticModel CR""",
    },
    "semantic_query": {
        "full": """\
SEMANTIC QUERY PLANE (requires KUBEFLOW_MCP_SEMANTIC_SERVER_URL):
- NEVER write raw SQL: select certified metrics and dimensions from the semantic layer instead
- Always ground names first: list_semantic_metrics(model) and list_semantic_dimensions(model)
- preview_semantic_sql(model, metrics, ...) -> dry-run compile governed SQL before querying the warehouse
- query_semantic_metric(model, metrics, ...) -> execute governed query and return bounded rows + SQL provenance
- Read semantic://guides/workflow-patterns for end-to-end flows""",
    },
}

__all__ = [
    "MODULE_INFO",
    "TOOLS",
    "CLIENT_TOOL_DESCRIPTIONS",
    "CLIENT_TOOL_ANNOTATIONS",
    "CLIENT_RESOURCES",
    "INSTRUCTION_SECTIONS",
    "SECTION_ORDER",
    "PHASE_TO_SECTION",
    *[t.__name__ for t in TOOLS],
]
