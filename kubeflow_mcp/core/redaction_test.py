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

"""Tests for core/redaction.py: tool-result redaction."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest

from kubeflow_mcp.core import server
from kubeflow_mcp.core.redaction import redact_result, redact_text

PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----"


@pytest.mark.parametrize(
    "text, leaked",
    [
        ("HF_TOKEN=hf_DUMMYAbCdEf1234567890", "hf_DUMMYAbCdEf1234567890"),
        ("DATABASE_URL=postgres://admin:DUMMYpw123@db:5432/x", "DUMMYpw123"),
        ("loaded ghp_" + "a" * 36, "ghp_" + "a" * 36),
        ("key github_pat_" + "A1_" * 10, "github_pat_"),
        ("using sk-proj-abc123DEF456ghi789", "sk-proj-abc123DEF456ghi789"),
        ("aws AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("Authorization: Bearer eyJhbGciOi.eyJzdWIiOiIx.c2ln", "eyJhbGciOi"),
        (f"dump:\n{PEM}\nend", "MIIabc"),
        (f"private_key: {PEM}", "MIIabc"),
        ("REDIS_URL=redis://:DUMMYpw123@cache:6379/0", "DUMMYpw123"),
        ("postgres://admin:p@ssDUMMY@db:5432/x", "ssDUMMY"),
    ],
)
def test_secret_is_redacted(text: str, leaked: str) -> None:
    assert leaked not in redact_text(text)


def test_url_keeps_user_and_host() -> None:
    assert redact_text("postgres://admin:pw@db:5432/x") == "postgres://admin:***@db:5432/x"
    assert redact_text("postgres://admin:p@ss@db:5432/x") == "postgres://admin:***@db:5432/x"


@pytest.mark.parametrize(
    "text",
    ["http://host:8080?email=a@b.com", "http://host:8080/p#a@b.com", "http://host:8080/a@b"],
)
def test_url_without_credentials_is_unchanged(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "epoch 3 loss: 0.31 total tokens: 1024",
        "commit 295bd7b9f0c1d2e3a4b5c6d7e8f901234567890a",
        "image sha256:" + "ab" * 32,
        "model meta-llama/Llama-3.2-1B-Instruct",
        "http://10.244.0.5:8000/mcp",
        "starting training job",
    ],
)
def test_ordinary_text_is_unchanged(text: str) -> None:
    assert redact_text(text) == text


def test_redact_result_recurses_and_keeps_non_strings() -> None:
    result = {
        "success": True,
        "data": {
            "lines": 4,
            "logs": "HF_TOKEN=hf_DUMMYAbCdEf1234567890",
            "items": ["sk-" + "a" * 20],
        },
        "pair": ("ok", "AKIAIOSFODNN7EXAMPLE"),
    }
    out = redact_result(result)
    assert out["success"] is True
    assert out["data"]["lines"] == 4
    assert "hf_DUMMY" not in out["data"]["logs"]
    assert "sk-aaaa" not in out["data"]["items"][0]
    assert "AKIA" not in out["pair"][1]
    assert out["pair"][0] == "ok"
    assert "hf_DUMMY" in result["data"]["logs"], "input must not be mutated"


def test_large_log_is_fast() -> None:
    big = ("epoch 1 loss: 0.31 step 100\n" * 40_000)[:1_000_000]
    start = time.monotonic()
    redact_text(big)
    assert time.monotonic() - start < 5


def test_unclosed_pem_markers_are_fast() -> None:
    start = time.monotonic()
    out = redact_text("-----BEGIN RSA PRIVATE KEY----- " * 8_000)
    assert time.monotonic() - start < 1
    assert out.count("BEGIN") == 8_000


def _log_tool() -> Callable[[], dict[str, Any]]:
    def get_training_logs() -> dict[str, Any]:
        return {"success": True, "data": {"logs": "HF_TOKEN=hf_DUMMYAbCdEf1234567890"}}

    return get_training_logs


def test_audit_wrap_redacts_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_redact_output", True)
    out = server._audit_wrap(_log_tool())()
    assert "hf_DUMMY" not in out["data"]["logs"]


def test_audit_wrap_opt_out_leaves_result() -> None:
    server.configure_redaction(False)
    try:
        out = server._audit_wrap(_log_tool())()
    finally:
        server.configure_redaction(True)
    assert "hf_DUMMY" in out["data"]["logs"]


def test_config_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from kubeflow_mcp.core.config import load_config

    # Ignore any developer config file so only the env var is under test.
    with patch("kubeflow_mcp.core.config._find_config_file", return_value=None):
        assert load_config().security.redact_tool_output is True
        monkeypatch.setenv("KUBEFLOW_MCP_REDACT_TOOL_OUTPUT", "off")
        assert load_config().security.redact_tool_output is False
