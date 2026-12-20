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

"""Tests for core/config.py — config loading, env overrides, defaults."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from tests.common import TestCase

from kubeflow_mcp.core.config import (
    ResilienceConfig,
    ServerConfig,
    _find_config_file,
    load_config,
)


def test_server_config_defaults():
    cfg = ServerConfig()
    assert cfg.persona == "readonly"
    assert cfg.transport == "stdio"
    assert cfg.instruction_tier == "full"
    assert cfg.mode == "full"
    assert cfg.clients == ["trainer"]


def test_server_config_custom_values():
    cfg = ServerConfig(
        persona="ml-engineer",
        transport="http",
        instruction_tier="compact",
        mode="progressive",
    )
    assert cfg.persona == "ml-engineer"
    assert cfg.transport == "http"
    assert cfg.instruction_tier == "compact"
    assert cfg.mode == "progressive"


def test_load_config_defaults_when_no_file():
    with patch("kubeflow_mcp.core.config._find_config_file", return_value=None):
        cfg = load_config()
    assert cfg.server.persona == "readonly"
    assert cfg.resilience.rate_limit == 10.0


@pytest.mark.parametrize(
    ("rate_limit", "rate_capacity"),
    [(0.0, 20.0), (-1.0, 20.0), (10.0, 0.0), (10.0, -1.0)],
)
def test_resilience_config_rejects_non_positive_values(rate_limit, rate_capacity):
    with pytest.raises(ValidationError):
        ResilienceConfig(rate_limit=rate_limit, rate_capacity=rate_capacity)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cb_failure_threshold", 0),
        ("cb_failure_threshold", -1),
        ("cb_recovery_timeout", -0.1),
    ],
)
def test_resilience_config_rejects_invalid_circuit_breaker_values(field, value):
    with pytest.raises(ValidationError):
        ResilienceConfig(**{field: value})


def test_resilience_config_allows_zero_recovery_timeout():
    cfg = ResilienceConfig(cb_recovery_timeout=0.0)
    assert cfg.cb_recovery_timeout == 0.0


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="KUBEFLOW_MCP_PERSONA overrides persona",
            config={"env": {"KUBEFLOW_MCP_PERSONA": "platform-admin"}},
            expected_output={"field": "server.persona", "value": "platform-admin"},
        ),
        TestCase(
            name="KUBEFLOW_MCP_INSTRUCTION_TIER overrides tier",
            config={"env": {"KUBEFLOW_MCP_INSTRUCTION_TIER": "minimal"}},
            expected_output={"field": "server.instruction_tier", "value": "minimal"},
        ),
        TestCase(
            name="KUBEFLOW_MCP_MODE overrides mode",
            config={"env": {"KUBEFLOW_MCP_MODE": "progressive"}},
            expected_output={"field": "server.mode", "value": "progressive"},
        ),
        TestCase(
            name="KUBEFLOW_MCP_RATE_LIMIT overrides rate limit",
            config={"env": {"KUBEFLOW_MCP_RATE_LIMIT": "5.0"}},
            expected_output={"field": "resilience.rate_limit", "value": 5.0},
        ),
        TestCase(
            name="KUBEFLOW_MCP_CB_FAILURE_THRESHOLD overrides threshold",
            config={"env": {"KUBEFLOW_MCP_CB_FAILURE_THRESHOLD": "10"}},
            expected_output={"field": "resilience.cb_failure_threshold", "value": 10},
        ),
    ],
)
def test_load_config_env_overrides(test_case):
    with (
        patch("kubeflow_mcp.core.config._find_config_file", return_value=None),
        patch.dict("os.environ", test_case.config["env"]),
    ):
        cfg = load_config()
    section, field = test_case.expected_output["field"].split(".")
    assert getattr(getattr(cfg, section), field) == test_case.expected_output["value"]


def test_load_config_filters_empty_client_entries(monkeypatch):
    monkeypatch.setenv("KUBEFLOW_MCP_CLIENTS", "trainer, ,optimizer,,")
    with patch("kubeflow_mcp.core.config._find_config_file", return_value=None):
        cfg = load_config()

    assert cfg.server.clients == ["trainer", "optimizer"]


def test_load_config_rejects_all_empty_client_entries(monkeypatch):
    monkeypatch.setenv("KUBEFLOW_MCP_CLIENTS", ",")
    with (
        patch("kubeflow_mcp.core.config._find_config_file", return_value=None),
        pytest.raises(ValueError, match="at least one client must be specified"),
    ):
        load_config()


@pytest.mark.parametrize(
    "clients",
    [
        "trainer",
        123,
        True,
        None,
        {"name": "trainer"},
        ["trainer", 123],
        ["trainer", None],
        [["trainer"]],
    ],
    ids=[
        "string",
        "integer",
        "boolean",
        "null",
        "mapping",
        "mixed-list",
        "null-item",
        "nested-list",
    ],
)
def test_load_config_rejects_invalid_server_clients_in_file(tmp_path, monkeypatch, clients):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"server": {"clients": clients}}))
    monkeypatch.delenv("KUBEFLOW_MCP_CLIENTS", raising=False)

    with pytest.raises(
        ValueError,
        match=r"server\.clients in configuration must be a list of strings",
    ):
        load_config(config_path=config_file)


@pytest.mark.parametrize(
    ("clients", "expected"),
    [(["trainer"], ["trainer"]), (["trainer", "spark"], ["trainer", "spark"])],
)
def test_load_config_accepts_server_clients_list_in_file(tmp_path, monkeypatch, clients, expected):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"server": {"clients": clients}}))
    monkeypatch.delenv("KUBEFLOW_MCP_CLIENTS", raising=False)

    cfg = load_config(config_path=config_file)

    assert cfg.server.clients == expected


@pytest.mark.parametrize(
    "clients",
    ["trainer", None, {"name": "trainer"}, ["trainer", 123]],
)
def test_load_config_environment_clients_override_invalid_file_value(
    tmp_path, monkeypatch, clients
):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({"server": {"clients": clients}}))
    monkeypatch.setenv("KUBEFLOW_MCP_CLIENTS", "spark, trainer")

    cfg = load_config(config_path=config_file)

    assert cfg.server.clients == ["spark", "trainer"]


def test_load_config_from_file(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.dump(
            {
                "server": {
                    "persona": "data-scientist",
                    "transport": "http",
                    "mode": "progressive",
                },
                "trainer": {"default_runtime": "torchtune-llama"},
            }
        )
    )
    cfg = load_config(config_path=config_file)
    assert cfg.server.persona == "data-scientist"
    assert cfg.server.mode == "progressive"
    assert cfg.trainer.default_runtime == "torchtune-llama"
    assert cfg.server.clients == ["trainer"]


def test_load_config_env_overrides_file(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.dump({"server": {"persona": "data-scientist"}}))
    with patch.dict("os.environ", {"KUBEFLOW_MCP_PERSONA": "platform-admin"}):
        cfg = load_config(config_path=config_file)
    assert cfg.server.persona == "platform-admin"


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("server: [invalid", "Failed to load configuration file"),
        ("- trainer\n- optimizer\n", "root must be a mapping"),
        ("null\n", "root must be a mapping"),
        ("~\n", "root must be a mapping"),
    ],
)
def test_load_config_rejects_invalid_yaml_and_non_mapping_roots(tmp_path, contents, message):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(contents)

    with pytest.raises(ValueError, match=message):
        load_config(config_path=config_file)


# TODO(test): test config_path that doesn't exist falls back to default search
# TODO(test): test auth config env overrides (KUBEFLOW_MCP_AUTH_TOKEN, KUBEFLOW_MCP_JWKS_URI)
# TODO(test): test OTEL env, controller namespace, and multiple clients


def test_load_config_rejects_missing_explicit_config_file(tmp_path):
    config_file = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(config_path=config_file)


def test_load_config_default_discovery_still_uses_defaults_if_no_file():
    with patch("kubeflow_mcp.core.config._find_config_file", return_value=None):
        cfg = load_config()
    assert cfg.server.clients == ["trainer"]


def test_find_config_file_prefers_project_local_config(tmp_path):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    (home_dir / ".kubeflow-mcp.yaml").write_text("server:\n  persona: readonly\n")
    local_config = tmp_path / ".kubeflow-mcp.yaml"
    local_config.write_text("server:\n  persona: ml-engineer\n")

    with (
        patch("kubeflow_mcp.core.config.Path.home", return_value=home_dir),
        patch("kubeflow_mcp.core.config.Path.cwd", return_value=tmp_path),
    ):
        assert _find_config_file() == local_config
