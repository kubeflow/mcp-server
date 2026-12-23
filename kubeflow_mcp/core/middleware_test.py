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

"""Tests for AuditIdentityMiddleware ContextVar bridge."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from kubeflow_mcp.core.middleware import (
    AuditIdentityMiddleware,
    ToolErrorMiddleware,
    _request_id_var,
    _user_id_var,
    get_mcp_request_id,
    get_user_id,
)
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.core.server import create_server


def _make_context(
    *,
    request_id: object = None,
    user_id: str | None = None,
    has_fastmcp_ctx: bool = True,
    meta_as_dict: bool = True,
) -> SimpleNamespace:
    """Build a minimal mock MiddlewareContext for testing."""
    ctx = SimpleNamespace()

    if has_fastmcp_ctx:
        fastmcp_ctx = SimpleNamespace()
        fastmcp_ctx.request_id = request_id
        ctx.fastmcp_context = fastmcp_ctx
    else:
        ctx.fastmcp_context = None

    if user_id is not None:
        if meta_as_dict:
            meta = {"user_id": user_id}
        else:
            meta = SimpleNamespace(user_id=user_id)
        ctx.request_context = SimpleNamespace(meta=meta)
    else:
        ctx.request_context = None

    return ctx


class TestAuditIdentityMiddleware:
    """Tests for the AuditIdentityMiddleware __call__ method."""

    def _run(self, coro):
        """Helper to run async code in tests."""
        return asyncio.get_event_loop().run_until_complete(coro)

    @pytest.fixture(autouse=True)
    def _clean_contextvars(self):
        """Ensure ContextVars are clean before and after each test."""
        _request_id_var.set(None)
        _user_id_var.set(None)
        yield
        _request_id_var.set(None)
        _user_id_var.set(None)

    async def test_extracts_request_id(self) -> None:
        """Middleware sets the request ContextVar from fastmcp_context."""
        context = _make_context(request_id=42)
        mw = AuditIdentityMiddleware()

        captured: dict[str, str | None] = {}

        async def call_next(_ctx):
            captured["request"] = get_mcp_request_id()
            return "ok"

        result = await mw(context, call_next)

        assert result == "ok"
        assert captured["request"] == "42"

    async def test_extracts_user_id_from_dict_meta(self) -> None:
        """Middleware extracts user_id when meta is a dict."""
        context = _make_context(user_id="alice@example.com", meta_as_dict=True)
        mw = AuditIdentityMiddleware()

        captured: dict[str, str | None] = {}

        async def call_next(_ctx):
            captured["user"] = get_user_id()
            return "ok"

        await mw(context, call_next)
        assert captured["user"] == "alice@example.com"

    async def test_extracts_user_id_from_object_meta(self) -> None:
        """Middleware extracts user_id when meta is an object with attributes."""
        context = _make_context(user_id="bob@example.com", meta_as_dict=False)
        mw = AuditIdentityMiddleware()

        captured: dict[str, str | None] = {}

        async def call_next(_ctx):
            captured["user"] = get_user_id()
            return "ok"

        await mw(context, call_next)
        assert captured["user"] == "bob@example.com"

    async def test_cleanup_after_request(self) -> None:
        """ContextVars are reset after the middleware completes."""
        context = _make_context(
            request_id=99,
            user_id="cleanup-user",
        )
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            # Values should be set during the call
            assert get_mcp_request_id() == "99"
            return "ok"

        await mw(context, call_next)

        # After completion, values should be restored to None
        assert get_mcp_request_id() is None
        assert get_user_id() is None

    async def test_cleanup_on_exception(self) -> None:
        """ContextVars are reset even when call_next raises."""
        context = _make_context(request_id=1)
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await mw(context, call_next)

        assert get_mcp_request_id() is None
        assert get_user_id() is None

    async def test_missing_fastmcp_context(self) -> None:
        """Middleware handles missing fastmcp_context gracefully."""
        context = _make_context(has_fastmcp_ctx=False)
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            return "ok"

        result = await mw(context, call_next)

        assert result == "ok"
        assert get_mcp_request_id() is None

    async def test_none_request_id(self) -> None:
        """When request_id is None, the ContextVar stays None."""
        context = _make_context(request_id=None)
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            assert get_mcp_request_id() is None
            return "ok"

        await mw(context, call_next)

    async def test_handles_exception_accessing_fastmcp_context(self) -> None:
        """Exceptions raised when reading fastmcp_context are swallowed."""

        class _FaultyContext:
            @property
            def fastmcp_context(self) -> Any:
                raise RuntimeError("fastmcp_context access failed")

            request_context = None

        seen: dict[str, Any] = {}

        async def call_next(_ctx: Any) -> str:
            seen["request_id"] = get_mcp_request_id()
            seen["user_id"] = get_user_id()
            return "ok"

        mw = AuditIdentityMiddleware()
        result = await mw(_FaultyContext(), call_next)
        assert result == "ok"
        assert seen == {"request_id": None, "user_id": None}

    async def test_handles_exception_accessing_request_id(self) -> None:
        """Exceptions raised when reading request_id are swallowed."""

        class _FaultyFastMCPContext:
            @property
            def request_id(self) -> Any:
                raise RuntimeError("request_id access failed")

        context = SimpleNamespace(
            fastmcp_context=_FaultyFastMCPContext(),
            request_context=None,
        )
        seen: dict[str, Any] = {}

        async def call_next(_ctx: Any) -> str:
            seen["request_id"] = get_mcp_request_id()
            seen["user_id"] = get_user_id()
            return "ok"

        mw = AuditIdentityMiddleware()
        result = await mw(context, call_next)
        assert result == "ok"
        assert seen == {"request_id": None, "user_id": None}

    async def test_handles_exception_accessing_request_context(self) -> None:
        """Exceptions raised when reading request_context keep request_id intact."""

        class _FaultyContext:
            fastmcp_context = SimpleNamespace(request_id=7)

            @property
            def request_context(self) -> Any:
                raise RuntimeError("request_context access failed")

        seen: dict[str, Any] = {}

        async def call_next(_ctx: Any) -> str:
            seen["request_id"] = get_mcp_request_id()
            seen["user_id"] = get_user_id()
            return "ok"

        mw = AuditIdentityMiddleware()
        result = await mw(_FaultyContext(), call_next)
        assert result == "ok"
        assert seen == {"request_id": "7", "user_id": None}

    async def test_no_request_context_for_user_id(self) -> None:
        """When request_context is None, user_id stays None."""
        context = _make_context(request_id=1)
        # request_context is None by default when user_id is not passed
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            assert get_user_id() is None
            return "ok"

        await mw(context, call_next)

    async def test_token_based_reset_restores_previous_value(self) -> None:
        """Token reset restores previous ContextVar value, not just None."""
        # Simulate an outer layer that set a value
        _request_id_var.set("outer-request")

        context = _make_context(request_id="inner-request")
        mw = AuditIdentityMiddleware()

        async def call_next(_ctx):
            # During the call, the inner value should be active
            assert get_mcp_request_id() == "inner-request"
            return "ok"

        await mw(context, call_next)

        # After middleware completes, the *outer* value should be restored
        assert get_mcp_request_id() == "outer-request"

    async def test_context_property_exception_handled_gracefully(self) -> None:
        """Exceptions raised when reading fastmcp_context or request_context are caught."""

        class BrokenContext:
            @property
            def fastmcp_context(self):
                raise RuntimeError("fastmcp_context error")

            @property
            def request_context(self):
                raise RuntimeError("request_context error")

        mw = AuditIdentityMiddleware()
        called = False

        async def call_next(_ctx):
            nonlocal called
            called = True
            return "ok"

        result = await mw(BrokenContext(), call_next)
        assert result == "ok"
        assert called is True
        assert get_mcp_request_id() is None
        assert get_user_id() is None

    async def test_fastmcp_request_id_property_exception_handled_gracefully(self) -> None:
        """Exceptions raised when reading request_id from fastmcp_context are caught."""

        class BrokenFastmcpCtx:
            @property
            def request_id(self):
                raise RuntimeError("request_id error")

        ctx = SimpleNamespace(fastmcp_context=BrokenFastmcpCtx(), request_context=None)
        mw = AuditIdentityMiddleware()
        called = False

        async def call_next(_ctx):
            nonlocal called
            called = True
            return "ok"

        result = await mw(ctx, call_next)
        assert result == "ok"
        assert called is True
        assert get_mcp_request_id() is None


class TestGetterFunctions:
    """Tests for the public getter functions."""

    def test_defaults_are_none(self) -> None:
        """All getters return None when no ContextVar is set."""
        # Reset to defaults
        _request_id_var.set(None)
        _user_id_var.set(None)

        assert get_mcp_request_id() is None
        assert get_user_id() is None

    def test_getters_return_set_values(self) -> None:
        """Getters return values when ContextVars are populated."""
        _request_id_var.set("test-request")
        _user_id_var.set("test-user")

        try:
            assert get_mcp_request_id() == "test-request"
            assert get_user_id() == "test-user"
        finally:
            _request_id_var.set(None)
            _user_id_var.set(None)


class TestToolErrorMiddleware:
    @staticmethod
    def _server() -> FastMCP:
        mcp = FastMCP("test")
        mcp.add_middleware(ToolErrorMiddleware())

        @mcp.tool
        def fails() -> dict:
            return {"success": False, "error": "bad name", "error_code": "VALIDATION_ERROR"}

        @mcp.tool
        def works() -> dict:
            return {"success": True, "items": []}

        return mcp

    async def test_error_result_sets_is_error(self) -> None:
        async with Client(self._server()) as client:
            result = await client.call_tool_mcp("fails", {})
        assert result.is_error is True
        assert result.structured_content == {
            "success": False,
            "error": "bad name",
            "error_code": "VALIDATION_ERROR",
        }

    async def test_success_result_keeps_is_error_false(self) -> None:
        async with Client(self._server()) as client:
            result = await client.call_tool_mcp("works", {})
        assert result.is_error is False
        assert result.structured_content == {"success": True, "items": []}

    async def test_server_marks_validation_error(self) -> None:
        previous_persona = get_effective_persona()
        try:
            async with Client(create_server()) as client:
                result = await client.call_tool_mcp("get_training_job", {"name": "Bad_Name"})
        finally:
            set_effective_persona(previous_persona)
        assert result.is_error is True
        assert result.structured_content["error_code"] == "VALIDATION_ERROR"
