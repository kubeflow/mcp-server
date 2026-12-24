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

"""Tests for the Ollama provider. No Ollama server is needed."""

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import httpx2
import pytest

from kubeflow_mcp.agents.ollama import OllamaProvider, _base_url
from kubeflow_mcp.agents.provider import (
    ContextOverflowError,
    Message,
    ProviderError,
    Reply,
    ToolCall,
    ToolSpec,
)


def _provider(handler: Callable[[httpx2.Request], httpx2.Response], **options: Any):
    return OllamaProvider("qwen3:8b", transport=httpx2.MockTransport(handler), **options)


def test_sends_the_conversation_and_parses_tool_calls() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/chat"
        sent.append(json.loads(request.content))
        call = {"function": {"name": "get_training_job", "arguments": {"name": "job-a"}}}
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        return httpx2.Response(200, json={"message": message})

    call = ToolCall("list_training_jobs", {"limit": 5})
    reply = _provider(handler, num_ctx=4096).chat(
        [
            Message("user", "status?"),
            Message("assistant", "", [call]),
            Message("tool", "{}", tool_name="list_training_jobs"),
        ],
        [ToolSpec("get_training_job", "Get a job", {"type": "object", "properties": {}})],
    )
    assert reply == Reply("", [ToolCall("get_training_job", {"name": "job-a"})])
    body = sent[0]
    assert body["stream"] is False
    assert body["options"] == {"num_ctx": 4096}
    assert body["truncate"] is False
    assert body["tools"][0]["function"]["name"] == "get_training_job"
    assert body["messages"][1]["tool_calls"] == [
        {"function": {"name": "list_training_jobs", "arguments": {"limit": 5}}}
    ]
    assert body["messages"][2]["tool_name"] == "list_training_jobs"


@pytest.mark.parametrize(("enabled", "shown"), [(True, "hm"), (False, "")])
def test_thinking_is_switched_off_unless_enabled(enabled: bool, shown: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        # Leaving the field out would let Ollama turn thinking on.
        assert json.loads(request.content)["think"] is enabled
        return httpx2.Response(200, json={"message": {"content": "ok", "thinking": "hm"}})

    assert _provider(handler, thinking=enabled).chat([], []) == Reply("ok", thinking=shown)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx2.Response(404, json={"error": "model not found"}), "ollama pull qwen3:8b"),
        (httpx2.Response(400, json={"error": "does not support tools"}), "does not support tools"),
        (httpx2.Response(502, text="<html>"), "HTTP 502"),
    ],
)
def test_error_answers_are_explained(response: httpx2.Response, expected: str) -> None:
    with pytest.raises(ProviderError, match=expected):
        _provider(lambda request: response).chat([], [])


def test_a_conversation_that_is_too_long_has_its_own_error() -> None:
    error = "request (6984 tokens) exceeds the available context size (2048 tokens)"
    with pytest.raises(ContextOverflowError):
        _provider(lambda request: httpx2.Response(400, json={"error": error})).chat([], [])


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx2.ConnectError("refused"), "ollama serve"),
        (httpx2.ReadTimeout("timed out"), "timed out"),
    ],
)
def test_connection_failures_are_explained(error: Exception, expected: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise error

    with pytest.raises(ProviderError, match=expected):
        _provider(handler).chat([], [])


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("", "http://127.0.0.1:11434"),
        ("gpu-box", "http://gpu-box:11434"),
        ("gpu-box:8080", "http://gpu-box:8080"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("0.0.0.0:11434", "http://127.0.0.1:11434"),
        ("https://ollama.example.com/", "https://ollama.example.com"),
    ],
)
def test_ollama_host_forms(host: str, url: str) -> None:
    assert _base_url(host) == url


@pytest.mark.parametrize(
    ("host", "proxied"),
    [("", False), ("localhost", False), ("[::1]", False), ("gpu-box", True)],
)
def test_a_local_model_is_never_reached_through_a_proxy(
    monkeypatch: pytest.MonkeyPatch, host: str, proxied: bool
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", host)
    with patch("kubeflow_mcp.agents.ollama.httpx2.Client") as client:
        OllamaProvider("qwen3:8b")
    assert client.call_args.kwargs["trust_env"] is proxied
