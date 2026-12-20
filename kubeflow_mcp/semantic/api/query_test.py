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

"""Tests for Semantic Server REST query-plane tools."""

import http.client
import io
import json
import urllib.request
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from urllib.error import HTTPError, URLError

import pytest

from kubeflow_mcp.common.utils import (
    SEMANTIC_ROLE_ENV,
    SEMANTIC_SERVER_URL_ENV,
    SEMANTIC_TOKEN_ENV,
    SEMANTIC_USER_ENV,
)
from kubeflow_mcp.semantic.api import _common
from kubeflow_mcp.semantic.api.query import (
    list_semantic_dimensions,
    list_semantic_metrics,
    preview_semantic_sql,
    query_semantic_metric,
)
from kubeflow_mcp.semantic.conftest import FakeJsonResponse


def _mock_opener(monkeypatch: pytest.MonkeyPatch, side_effect: Any) -> MagicMock:
    opener = MagicMock(name="OpenerDirector")
    opener.open.side_effect = side_effect
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: opener)
    return opener


class TestSemanticQueryTools:
    def test_requires_configured_server_url(self, semantic_apis: SimpleNamespace) -> None:
        res = list_semantic_metrics("retail")

        assert res["error_code"] == "VALIDATION_ERROR"
        assert SEMANTIC_SERVER_URL_ENV in res["error"]

    @pytest.mark.parametrize("bad_model", ["", "../secret", "a/b", "has space", None])
    def test_rejects_invalid_model_names(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        bad_model: Any,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        opener = _mock_opener(monkeypatch, AssertionError("must not call server"))

        assert list_semantic_metrics(bad_model)["error_code"] == "VALIDATION_ERROR"
        assert list_semantic_dimensions(bad_model)["error_code"] == "VALIDATION_ERROR"
        opener.open.assert_not_called()

    def test_list_metrics_and_dimensions_send_auth_headers(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com/")
        monkeypatch.setenv(SEMANTIC_TOKEN_ENV, "jwt-secret")
        monkeypatch.setenv(SEMANTIC_USER_ENV, "alice")
        monkeypatch.setenv(SEMANTIC_ROLE_ENV, "analyst")

        calls: list[dict[str, Any]] = []

        def fake_open(req: urllib.request.Request, timeout: int) -> FakeJsonResponse:
            calls.append(
                {
                    "url": req.full_url,
                    "method": req.get_method(),
                    "headers": dict(req.header_items()),
                }
            )
            if req.full_url.endswith("/metrics"):
                return FakeJsonResponse({"model": "retail", "metrics": [{"name": "total_revenue"}]})
            return FakeJsonResponse(
                {"model": "retail", "dimensions": [{"name": "orders.region", "is_time": False}]}
            )

        _mock_opener(monkeypatch, fake_open)

        metrics_data = list_semantic_metrics("retail")["data"]
        dims_data = list_semantic_dimensions("retail")["data"]

        assert metrics_data["total"] == 1
        assert metrics_data["metrics"][0]["name"] == "total_revenue"
        assert dims_data["total"] == 1
        assert calls[0]["url"] == "https://semantic.example.com/v1/models/retail/metrics"
        assert calls[1]["url"] == "https://semantic.example.com/v1/models/retail/dimensions"
        assert calls[0]["headers"]["Authorization"] == "Bearer jwt-secret"
        assert calls[0]["headers"]["X-semantic-user"] == "alice"
        assert calls[0]["headers"]["X-semantic-role"] == "analyst"

    def test_preview_semantic_sql_sends_exact_camel_case_wire_format(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        captured: dict[str, Any] = {}

        def fake_open(req: urllib.request.Request, timeout: int) -> FakeJsonResponse:
            captured["url"] = req.full_url
            captured["body"] = json.loads((req.data or b"{}").decode("utf-8"))
            return FakeJsonResponse(
                {
                    "plan": {
                        "model": "retail",
                        "modelVersion": "v1-abc",
                        "sql": "SELECT region, SUM(amount) FROM iceberg.retail_db.orders GROUP BY 1",
                        "requestHash": "sha256:123",
                        "role": "analyst",
                    },
                    "cachedPlan": True,
                }
            )

        _mock_opener(monkeypatch, fake_open)

        data = preview_semantic_sql(
            model="retail",
            metrics=["total_revenue"],
            dimensions=["orders.region", "orders.order_date"],
            filters=[{"field": "orders.region", "op": "in", "values": ["US", "EU"]}],
            metric_filters=[{"metric": "total_revenue", "op": ">", "value": 100}],
            time_grain="Month",
            order_by=[
                {"field": "total_revenue", "direction": "DESC"},
                {"field": "orders.region", "direction": "asc"},
            ],
            limit=10,
        )["data"]

        assert captured["url"] == "https://semantic.example.com/v1/models/retail/sql"
        assert captured["body"] == {
            "metrics": ["total_revenue"],
            "dimensions": ["orders.region", "orders.order_date"],
            "filters": [{"field": "orders.region", "op": "IN", "values": ["US", "EU"]}],
            "metricFilters": [{"metric": "total_revenue", "op": ">", "value": 100}],
            "timeGrain": "month",
            "orderBy": [
                {"field": "total_revenue", "direction": "desc"},
                {"field": "orders.region", "direction": "asc"},
            ],
            "limit": 10,
        }
        assert data["sql"].startswith("SELECT")
        assert data["cached_plan"] is True
        assert data["model_version"] == "v1-abc"

    def test_query_semantic_metric_bounds_rows_and_preserves_provenance(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        big_rows = [["US", "x" * 2000] for _ in range(20)]
        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse(
                {
                    "model": "retail",
                    "modelVersion": "v1-abc",
                    "columns": ["region", "payload"],
                    "rows": big_rows,
                    "rowCount": 20,
                    "sql": "SELECT region, payload FROM ...",
                    "requestHash": "hash-1",
                    "role": "analyst",
                    "cachedPlan": False,
                    "cachedResult": True,
                    "elapsedMs": 42,
                }
            ),
        )

        data = query_semantic_metric("retail", metrics=["total_revenue"], limit=20)["data"]

        assert data["row_count"] < 20
        assert data["total_rows_returned"] == 20
        assert data["rows_truncated"] is True
        assert data["sql"] == "SELECT region, payload FROM ..."
        assert data["cached_result"] is True
        assert data["elapsed_ms"] == 42

    def test_validates_query_arguments_before_http(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        opener = _mock_opener(monkeypatch, AssertionError("should not call server"))

        assert preview_semantic_sql("retail", metrics=[])["error_code"] == "VALIDATION_ERROR"
        assert (
            preview_semantic_sql("retail", metrics=["m"], filters=[{"field": "a.b", "op": "DROP"}])[
                "error_code"
            ]
            == "VALIDATION_ERROR"
        )
        assert (
            preview_semantic_sql(
                "retail",
                metrics=["m"],
                metric_filters=[{"metric": "m", "op": "BETWEEN", "values": [1]}],
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            preview_semantic_sql("retail", metrics=["m"], time_grain="decade")["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            preview_semantic_sql(
                "retail", metrics=["m"], order_by=[{"field": "m", "direction": "sideways"}]
            )["error_code"]
            == "VALIDATION_ERROR"
        )
        assert (
            query_semantic_metric("retail", metrics=["m"], limit=999)["error_code"]
            == "VALIDATION_ERROR"
        )
        opener.open.assert_not_called()

    @pytest.mark.parametrize(
        ("status", "expected_code"),
        [
            (400, "VALIDATION_ERROR"),
            (401, "PERMISSION_DENIED"),
            (403, "PERMISSION_DENIED"),
            (404, "RESOURCE_NOT_FOUND"),
            (429, "RATE_LIMITED"),
            (500, "SDK_ERROR"),
        ],
    )
    def test_maps_http_status_codes(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        expected_code: str,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        err = HTTPError(
            "https://semantic.example.com/v1/models/retail/metrics",
            status,
            "Err",
            {},
            io.BytesIO(b'{"error":"metric denied"}'),
        )
        _mock_opener(monkeypatch, err)

        res = list_semantic_metrics("retail")

        assert res["error_code"] == expected_code
        assert "metric denied" in res["error"]

    def test_handles_network_error_oversized_response_and_redirects(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        _mock_opener(monkeypatch, URLError("connection refused"))
        assert list_semantic_metrics("retail")["error_code"] == "SDK_ERROR"

        monkeypatch.setattr(_common, "MAX_HTTP_RESPONSE_BYTES", 16)
        _mock_opener(monkeypatch, lambda req, timeout: FakeJsonResponse(b"{" + b"a" * 50 + b"}"))
        assert list_semantic_metrics("retail")["error_code"] == "VALIDATION_ERROR"

        handler = _common._NoRedirectHandler()
        req = urllib.request.Request("https://semantic.example.com/v1/models/retail/metrics")
        with pytest.raises(HTTPError, match="Redirect refused"):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com")

    def test_rejects_malformed_server_payloads_and_accepts_empty_lists(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")

        _mock_opener(monkeypatch, lambda req, timeout: FakeJsonResponse({"metrics": 1}))
        assert list_semantic_metrics("retail")["error_code"] == "SDK_ERROR"

        _mock_opener(monkeypatch, lambda req, timeout: FakeJsonResponse({"dimensions": "bad"}))
        assert list_semantic_dimensions("retail")["error_code"] == "SDK_ERROR"

        _mock_opener(monkeypatch, lambda req, timeout: FakeJsonResponse({}))
        assert preview_semantic_sql("retail", metrics=["m"])["error_code"] == "SDK_ERROR"

        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse(
                {"rows": {}, "columns": ["a"], "sql": "SELECT 1"}
            ),
        )
        assert query_semantic_metric("retail", metrics=["m"])["error_code"] == "SDK_ERROR"

        # Valid empty lists still succeed.
        _mock_opener(monkeypatch, lambda req, timeout: FakeJsonResponse({"metrics": []}))
        assert list_semantic_metrics("retail")["data"]["metrics"] == []

        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse(
                {"columns": ["region"], "rows": [], "rowCount": 0, "sql": "SELECT region FROM t"}
            ),
        )
        ok = query_semantic_metric("retail", metrics=["m"])
        assert ok["success"] is True
        assert ok["data"]["rows"] == []

    def test_enforces_complete_response_character_budget_without_cutting_sql(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")
        huge_sql = "SELECT " + ("x" * (_common.MAX_QUERY_CHARS + 500))

        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse({"plan": {"sql": huge_sql}}),
        )
        assert preview_semantic_sql("retail", metrics=["m"])["error_code"] == "VALIDATION_ERROR"

        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse(
                {"columns": ["a"], "rows": [[1]], "rowCount": 1, "sql": huge_sql}
            ),
        )
        assert query_semantic_metric("retail", metrics=["m"])["error_code"] == "VALIDATION_ERROR"

        # Discovery lists are bounded to stay within MAX_QUERY_CHARS.
        many_metrics = [{"name": f"m_{i}", "description": "d" * 500} for i in range(40)]
        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse({"model": "retail", "metrics": many_metrics}),
        )
        res = list_semantic_metrics("retail")
        assert res["success"] is True
        assert res["data"]["truncated"] is True
        assert len(json.dumps(res, separators=(",", ":"))) <= _common.MAX_QUERY_CHARS

    def test_rejects_bearer_token_over_plain_http_and_accepts_uppercase_https(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "http://semantic.internal:8080")
        monkeypatch.setenv(SEMANTIC_TOKEN_ENV, "jwt-secret")
        opener = _mock_opener(monkeypatch, AssertionError("must not open HTTP request with token"))

        res = list_semantic_metrics("retail")

        assert res["error_code"] == "VALIDATION_ERROR"
        assert "https://" in res["error"]
        opener.open.assert_not_called()

        # Uppercase HTTPS is normalized and sends the bearer token normally.
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "HTTPS://semantic.example.com/")
        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse({"model": "retail", "metrics": []}),
        )
        ok = list_semantic_metrics("retail")
        assert ok["success"] is True

    @pytest.mark.parametrize(
        ("env_var", "value"),
        [
            (SEMANTIC_USER_ENV, "alice"),
            (SEMANTIC_ROLE_ENV, "analyst"),
        ],
    )
    def test_rejects_header_mode_auth_over_plain_http(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
        env_var: str,
        value: str,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "http://semantic.internal:8080")
        monkeypatch.setenv(env_var, value)
        opener = _mock_opener(monkeypatch, AssertionError("must not send identity over HTTP"))

        res = list_semantic_metrics("retail")

        assert res["error_code"] == "VALIDATION_ERROR"
        assert env_var in res["error"]
        assert "https://" in res["error"]
        opener.open.assert_not_called()

    def test_allows_unauthenticated_in_cluster_http(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "http://semantic.internal:8080")
        _mock_opener(
            monkeypatch,
            lambda req, timeout: FakeJsonResponse({"model": "retail", "metrics": []}),
        )

        res = list_semantic_metrics("retail")

        assert res["success"] is True

    def test_maps_incomplete_read_on_body_and_error_body_to_tool_error(
        self,
        semantic_apis: SimpleNamespace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(SEMANTIC_SERVER_URL_ENV, "https://semantic.example.com")

        class _BrokenResp(FakeJsonResponse):
            def read(self, size: int | None = -1) -> bytes:
                raise http.client.IncompleteRead(b"partial")

        _mock_opener(monkeypatch, lambda req, timeout: _BrokenResp(b""))
        res1 = list_semantic_metrics("retail")
        assert res1["success"] is False
        assert res1["error_code"] == "SDK_ERROR"

        class _BrokenErrBody:
            def read(self, size: int = -1) -> bytes:
                raise http.client.IncompleteRead(b"err")

        http_err = HTTPError(
            "https://semantic.example.com/v1/models/retail/metrics",
            502,
            "Bad Gateway",
            {},
            _BrokenErrBody(),  # type: ignore[arg-type]
        )
        _mock_opener(monkeypatch, http_err)
        res2 = list_semantic_metrics("retail")
        assert res2["success"] is False
        assert res2["error_code"] == "SDK_ERROR"
