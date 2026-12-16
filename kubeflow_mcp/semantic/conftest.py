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

"""Shared fixtures and factories for the Semantic Operator client tests."""

import io
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from kubeflow_mcp.common.utils import (
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    SEMANTIC_NAMESPACE_ENV,
    SEMANTIC_ROLE_ENV,
    SEMANTIC_SERVER_URL_ENV,
    SEMANTIC_TOKEN_ENV,
    SEMANTIC_USER_ENV,
)

CREATED = "2026-11-15T10:00:00Z"


def sample_connection() -> dict[str, Any]:
    return {
        "catalog": "iceberg",
        "database": "retail_db",
        "viewDatabase": "semantic_views",
    }


def sample_ossie(name: str = "retail") -> dict[str, Any]:
    return {
        "name": name,
        "description": "Retail revenue and order metrics",
        "datasets": [
            {
                "name": "orders",
                "source": "orders",
                "primary_key": ["order_id"],
                "description": "Customer orders",
                "fields": [
                    {
                        "name": "order_date",
                        "expression": {
                            "dialects": [{"dialect": "ANSI_SQL", "expression": "order_date"}]
                        },
                        "dimension": {"is_time": True},
                    },
                    {
                        "name": "region",
                        "expression": {
                            "dialects": [{"dialect": "ANSI_SQL", "expression": "region"}]
                        },
                        "dimension": {"is_time": False},
                    },
                    {
                        "name": "amount",
                        "expression": {
                            "dialects": [{"dialect": "ANSI_SQL", "expression": "amount"}]
                        },
                    },
                ],
            }
        ],
        "relationships": [
            {
                "name": "orders_to_store",
                "from": "orders",
                "to": "store",
                "from_columns": ["store_id"],
                "to_columns": ["id"],
            }
        ],
        "metrics": [
            {
                "name": "total_revenue",
                "description": "Sum of completed order amounts",
                "expression": {
                    "dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(orders.amount)"}]
                },
            }
        ],
    }


def make_semantic_model(
    name: str = "retail",
    *,
    namespace: str = "analytics",
    ossie_name: str | None = None,
    managed: bool = True,
    model_version: str = "v1-abc123",
    validated: str = "True",
    compiled: str = "True",
    published: str = "True",
    drift_detected: str = "False",
    views_ready: str | None = "True",
    views: list[dict[str, Any]] | None = None,
    bindings: list[dict[str, Any]] | None = None,
    resource_version: str = "42",
    uid: str = "uid-123",
    generation: int = 1,
    observed_generation: int | None = 1,
) -> dict[str, Any]:
    labels: dict[str, str] = {}
    if managed:
        labels[MCP_MANAGED_LABEL] = MCP_MANAGED_VALUE
    conditions = [
        {
            "type": "Validated",
            "status": validated,
            "reason": "Valid" if validated == "True" else "InvalidSpec",
            "message": "Spec validated" if validated == "True" else "Cyclic join graph",
            "lastTransitionTime": CREATED,
        },
        {
            "type": "Compiled",
            "status": compiled,
            "reason": "Compiled" if compiled == "True" else "CompileError",
            "message": "Compiled model" if compiled == "True" else "Invalid expression",
            "lastTransitionTime": CREATED,
        },
        {
            "type": "Published",
            "status": published,
            "reason": "Published" if published == "True" else "NotPublished",
            "message": "Published ConfigMap" if published == "True" else "Publish failed",
            "lastTransitionTime": CREATED,
        },
        {
            "type": "DriftDetected",
            "status": drift_detected,
            "reason": "SchemaDrift" if drift_detected == "True" else "NoDrift",
            "message": (
                "Column 'amount' missing in iceberg.retail_db.orders"
                if drift_detected == "True"
                else "All bindings match"
            ),
            "lastTransitionTime": CREATED,
        },
    ]
    if views_ready is not None:
        conditions.append(
            {
                "type": "ViewsReady",
                "status": views_ready,
                "reason": "ViewsReady" if views_ready == "True" else "ViewError",
                "message": "Views synced" if views_ready == "True" else "DDL denied",
                "lastTransitionTime": CREATED,
            }
        )
    default_views = [
        {
            "name": "v_revenue_monthly",
            "metrics": ["total_revenue"],
            "dimensions": ["orders.order_date"],
            "timeGrain": "month",
            "role": "analyst",
        }
    ]
    default_bindings = [
        {
            "dataset": "orders",
            "table": "iceberg.retail_db.orders",
            "drift": ("column 'amount' removed" if drift_detected == "True" else ""),
        }
    ]
    status_block: dict[str, Any] = {
        "modelVersion": model_version,
        "publishedConfigMap": f"semantic-model-{name}",
        "bindings": bindings if bindings is not None else default_bindings,
        "conditions": conditions,
    }
    if observed_generation is not None:
        status_block["observedGeneration"] = observed_generation
    return {
        "apiVersion": "semantic.ossie.io/v1alpha1",
        "kind": "SemanticModel",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "uid": uid,
            "generation": generation,
            "resourceVersion": resource_version,
            "creationTimestamp": CREATED,
            "labels": labels,
        },
        "spec": {
            "connection": sample_connection(),
            "ossie": sample_ossie(ossie_name or name),
            "governance": {
                "defaultRole": "analyst",
                "roles": [
                    {
                        "name": "analyst",
                        "allowMetrics": ["total_*"],
                        "denyFields": ["orders.ssn"],
                        "rowFilters": [{"dataset": "orders", "predicate": "region = 'US'"}],
                    }
                ],
                "external": {"providerRef": "opa-prod"},
            },
            "views": views if views is not None else default_views,
        },
        "status": status_block,
    }


def make_event(
    reason: str = "Published",
    message: str = "Published model v1",
    event_type: str = "Normal",
    ts: datetime | None = None,
) -> SimpleNamespace:
    timestamp = ts or datetime(2026, 11, 15, 10, 5, tzinfo=timezone.utc)
    return SimpleNamespace(
        type=event_type,
        reason=reason,
        message=message,
        count=1,
        first_timestamp=timestamp,
        last_timestamp=timestamp,
        event_time=None,
        source=SimpleNamespace(component="semantic-operator"),
    )


class FakeJsonResponse(io.BytesIO):
    """Minimal ``urllib`` JSON response stub."""

    def __init__(self, payload: Any, *, status: int = 200) -> None:
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        super().__init__(raw)
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def __enter__(self) -> "FakeJsonResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@pytest.fixture
def semantic_apis(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Wire mocked K8s CustomObjectsApi and CoreV1Api and clear host env vars."""
    custom_api = MagicMock(name="CustomObjectsApi")
    core_api = MagicMock(name="CoreV1Api")

    for module_path in (
        "kubeflow_mcp.semantic.api._common",
        "kubeflow_mcp.semantic.api.discovery",
        "kubeflow_mcp.semantic.api.monitoring",
        "kubeflow_mcp.semantic.api.lifecycle",
        "kubeflow_mcp.common.utils",
    ):
        monkeypatch.setattr(f"{module_path}.get_custom_objects_api", lambda: custom_api)
    monkeypatch.setattr("kubeflow_mcp.semantic.api.monitoring.get_core_v1_api", lambda: core_api)
    monkeypatch.setattr(
        "kubeflow_mcp.semantic.api._common.get_semantic_effective_namespace",
        lambda namespace=None: namespace or "analytics",
    )
    monkeypatch.setattr("kubeflow_mcp.core.policy.get_allowed_namespaces", lambda: None)

    for var in (
        SEMANTIC_SERVER_URL_ENV,
        SEMANTIC_TOKEN_ENV,
        SEMANTIC_USER_ENV,
        SEMANTIC_ROLE_ENV,
        SEMANTIC_NAMESPACE_ENV,
    ):
        monkeypatch.delenv(var, raising=False)

    return SimpleNamespace(custom=custom_api, core=core_api)
