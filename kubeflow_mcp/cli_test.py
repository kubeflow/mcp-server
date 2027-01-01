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
"""Test CLI commands."""

import sys
from dataclasses import dataclass, field
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from kubeflow_mcp.cli import cli


def test_cli_version():
    from kubeflow_mcp import __version__

    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_status_command():
    runner = CliRunner()
    result = runner.invoke(cli, ["status"])
    assert result.exit_code == 0
    assert "trainer" in result.output
    assert "implemented" in result.output


def test_status_shows_stubs():
    runner = CliRunner()
    result = runner.invoke(cli, ["status"])
    assert "optimizer" in result.output
    assert "stub" in result.output


# --- serve: input validation ---


def test_serve_rejects_invalid_persona():
    runner = CliRunner()
    result = runner.invoke(cli, ["serve", "--persona", "hacker"])
    assert result.exit_code == 2
    assert "invalid value" in result.output.lower()


def test_serve_rejects_invalid_transport():
    runner = CliRunner()
    result = runner.invoke(cli, ["serve", "--transport", "websocket"])
    assert result.exit_code == 2
    assert "invalid value" in result.output.lower()


# --- serve: wiring — create_server receives correct args, server.run is called ---


def _make_default_config(**overrides):
    """Build a fake Config with sensible defaults, applying *overrides* to server fields."""
    from kubeflow_mcp.core.config import Config, LoggingConfig, ServerConfig

    server_kwargs = dict(
        clients=["trainer"],
        persona="readonly",
        transport="stdio",
    )
    server_kwargs.update(overrides)
    return Config(server=ServerConfig(**server_kwargs), logging=LoggingConfig())


def _make_serve_mocks(config=None):
    """Return (mock_server, mock_create_server, sys.modules patch dict) for serve tests.

    serve() does lazy imports of core.logging, core.server, core.config,
    core.auth, and core.resilience — patch sys.modules so those imports
    resolve to mocks regardless of whether the modules exist on the current branch.
    """
    if config is None:
        config = _make_default_config()

    mock_server = MagicMock()
    mock_create_server = MagicMock(return_value=mock_server)
    mock_configure_resilience = MagicMock()
    mock_setup_logging = MagicMock(return_value=MagicMock())
    mock_load_config = MagicMock(return_value=config)
    mock_build_auth_provider = MagicMock(return_value=None)
    mock_configure_circuit_breaker = MagicMock()
    mock_setup_tracing = MagicMock(return_value=False)

    fake_server_mod = MagicMock()
    fake_server_mod.create_server = mock_create_server
    fake_server_mod.configure_resilience = mock_configure_resilience
    fake_logging_mod = MagicMock()
    fake_logging_mod.setup_logging = mock_setup_logging
    fake_config_mod = MagicMock()
    fake_config_mod.load_config = mock_load_config
    fake_auth_mod = MagicMock()
    fake_auth_mod.build_auth_provider = mock_build_auth_provider
    fake_resilience_mod = MagicMock()
    fake_resilience_mod.configure_circuit_breaker = mock_configure_circuit_breaker
    fake_telemetry_mod = MagicMock()
    fake_telemetry_mod.setup_tracing = mock_setup_tracing

    modules_patch = {
        "kubeflow_mcp.core.server": fake_server_mod,
        "kubeflow_mcp.core.logging": fake_logging_mod,
        "kubeflow_mcp.core.config": fake_config_mod,
        "kubeflow_mcp.core.auth": fake_auth_mod,
        "kubeflow_mcp.core.resilience": fake_resilience_mod,
        "kubeflow_mcp.core.telemetry": fake_telemetry_mod,
    }
    return mock_server, mock_create_server, modules_patch


def test_serve_passes_clients_and_persona():
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(
            cli,
            ["serve", "--clients", "trainer,optimizer", "--persona", "data-scientist"],
        )

    mock_create_server.assert_called_once_with(
        clients=["trainer", "optimizer"],
        persona="data-scientist",
        mode="full",
        instruction_tier="full",
        auth_provider=None,
    )
    mock_server.run.assert_called_once()


def test_serve_rejects_unknown_persona_from_env_or_config():
    """A persona from the env var or config file gets the same usage error as --persona."""
    _, mock_create_server, modules_patch = _make_serve_mocks(
        config=_make_default_config(persona="bogus")
    )

    with patch.dict(sys.modules, modules_patch):
        result = CliRunner().invoke(cli, ["serve"])

    assert result.exit_code == 2
    assert "Unknown persona: bogus" in result.output
    assert "Traceback" not in result.output
    mock_create_server.assert_not_called()


@pytest.mark.parametrize(
    ("policy_text", "message"),
    [
        ('policy:\n  read_only: true\n  deny: ["delete_*"\n', "Failed to load policy file"),
        ("policy:\n  deny: risk:destructive\n", "'policy.deny' must be a list of strings"),
        ("policy:\n  read_only: 'false'\n", "'policy.read_only' must be true or false"),
    ],
    ids=["unparseable", "single-string", "wrong-type"],
)
def test_serve_reports_policy_file_errors_without_traceback(
    tmp_path, monkeypatch, policy_text, message
):
    """A policy file that cannot be used still stops the server, with its message only."""
    from kubeflow_mcp.core.policy import reload_policy

    policy_path = tmp_path / ".kf-mcp-policy.yaml"
    policy_path.write_text(policy_text)
    monkeypatch.setattr("kubeflow_mcp.core.config._find_config_file", lambda: None)
    monkeypatch.setattr("kubeflow_mcp.core.policy._get_policy_paths", lambda: [policy_path])
    reload_policy()
    try:
        result = CliRunner().invoke(cli, ["serve"])
    finally:
        reload_policy()

    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, RuntimeError)


def test_serve_rejects_unknown_persona_from_real_environment(monkeypatch):
    """KUBEFLOW_MCP_PERSONA goes through the real load_config(), with no config or policy file."""
    from kubeflow_mcp.core.policy import reload_policy

    monkeypatch.setattr("kubeflow_mcp.core.config._find_config_file", lambda: None)
    monkeypatch.setattr("kubeflow_mcp.core.policy._get_policy_paths", lambda: [])
    reload_policy()
    try:
        result = CliRunner().invoke(cli, ["serve"], env={"KUBEFLOW_MCP_PERSONA": "bogus"})
    finally:
        reload_policy()

    assert result.exit_code == 2
    assert "Unknown persona: bogus" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("args", "config_persona"),
    [
        (["serve", "--persona", "my-custom-role"], "readonly"),
        (["serve"], "my-custom-role"),
    ],
    ids=["flag", "env-or-config"],
)
def test_serve_accepts_custom_persona(tmp_policy_file, args, config_persona):
    """A custom persona from the policy file works from the flag and from env/config."""
    from kubeflow_mcp.core.policy import reload_policy

    tmp_policy_file(
        {"personas": {"my-custom-role": {"inherit": "readonly", "tools": ["fine_tune"]}}}
    )
    _, mock_create_server, modules_patch = _make_serve_mocks(
        config=_make_default_config(persona=config_persona)
    )

    try:
        with patch.dict(sys.modules, modules_patch):
            result = CliRunner().invoke(cli, args)
    finally:
        reload_policy()

    assert result.exit_code == 0, result.output
    assert mock_create_server.call_args.kwargs["persona"] == "my-custom-role"


def test_serve_filters_empty_cli_client_entries():
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--clients", "trainer, ,optimizer,,"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["clients"] == ["trainer", "optimizer"]


def test_serve_rejects_all_empty_cli_client_entries():
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        result = runner.invoke(cli, ["serve", "--clients", ","])

    assert result.exit_code != 0
    assert "at least one client must be specified" in result.output
    mock_create_server.assert_not_called()
    mock_server.run.assert_not_called()


def test_serve_http_transport_uses_streamable_http():
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "http"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("transport") == "streamable-http"
    assert kwargs.get("stateless_http") is True


def test_serve_http_no_stateless_flag_disables_stateless():
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "http", "--no-stateless-http"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("stateless_http") is False


def test_serve_http_stateless_flag_overrides_config():
    config = _make_default_config(transport="http", stateless_http=False)
    mock_server, _, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--stateless-http"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("stateless_http") is True


def test_serve_http_stateless_http_config_fallback():
    config = _make_default_config(transport="http", stateless_http=False)
    mock_server, _, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("stateless_http") is False


def test_serve_http_stateless_http_env_false():
    mock_server = MagicMock()
    with (
        patch("kubeflow_mcp.core.config._get_config_paths", return_value=[]),
        patch("kubeflow_mcp.core.policy._get_policy_paths", return_value=[]),
        patch("kubeflow_mcp.core.logging.setup_logging", return_value=MagicMock()),
        patch("kubeflow_mcp.core.telemetry.setup_tracing", return_value=False),
        patch("kubeflow_mcp.core.resilience.configure_circuit_breaker"),
        patch("kubeflow_mcp.core.server.configure_resilience"),
        patch("kubeflow_mcp.core.server.create_server", return_value=mock_server),
    ):
        result = CliRunner().invoke(
            cli,
            ["serve", "--transport", "http"],
            env={"KUBEFLOW_MCP_STATELESS_HTTP": "false"},
        )

    assert result.exit_code == 0, result.output
    _, kwargs = mock_server.run.call_args
    assert kwargs.get("stateless_http") is False


def test_serve_http_stateless_flag_overrides_env():
    mock_server = MagicMock()
    with (
        patch("kubeflow_mcp.core.config._get_config_paths", return_value=[]),
        patch("kubeflow_mcp.core.policy._get_policy_paths", return_value=[]),
        patch("kubeflow_mcp.core.logging.setup_logging", return_value=MagicMock()),
        patch("kubeflow_mcp.core.telemetry.setup_tracing", return_value=False),
        patch("kubeflow_mcp.core.resilience.configure_circuit_breaker"),
        patch("kubeflow_mcp.core.server.configure_resilience"),
        patch("kubeflow_mcp.core.server.create_server", return_value=mock_server),
    ):
        result = CliRunner().invoke(
            cli,
            ["serve", "--transport", "http", "--stateless-http"],
            env={"KUBEFLOW_MCP_STATELESS_HTTP": "false"},
        )

    assert result.exit_code == 0, result.output
    _, kwargs = mock_server.run.call_args
    assert kwargs.get("stateless_http") is True


def test_serve_reports_invalid_stateless_http_env_cleanly():
    with (
        patch("kubeflow_mcp.core.config._get_config_paths", return_value=[]),
        patch("kubeflow_mcp.core.server.create_server") as mock_create_server,
    ):
        result = CliRunner().invoke(
            cli,
            ["serve", "--transport", "http"],
            env={"KUBEFLOW_MCP_STATELESS_HTTP": "sometimes"},
        )

    assert result.exit_code == 1
    assert "Invalid boolean value for KUBEFLOW_MCP_STATELESS_HTTP" in result.output
    assert "Traceback" not in result.output
    mock_create_server.assert_not_called()


def test_serve_stdio_does_not_pass_stateless_http():
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "stdio"])

    _, kwargs = mock_server.run.call_args
    assert "stateless_http" not in kwargs


def test_serve_sse_transport_uses_sse():
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "sse"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("transport") == "sse"
    assert "stateless_http" not in kwargs


def test_serve_sse_transport_logs_deprecation_warning():
    mock_server, _, modules_patch = _make_serve_mocks()
    logger = modules_patch["kubeflow_mcp.core.logging"].setup_logging.return_value

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "sse"])

    warnings = [c.args[0] for c in logger.warning.call_args_list]
    assert any("SSE transport is deprecated" in w for w in warnings)
    mock_server.run.assert_called_once()


def test_serve_sse_transport_calls_build_auth_provider():
    mock_server, _, modules_patch = _make_serve_mocks()
    mock_build_auth_provider = modules_patch["kubeflow_mcp.core.auth"].build_auth_provider

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "sse"])

    mock_build_auth_provider.assert_called_once()


def test_serve_progressive_mode():
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--mode", "progressive"])

    mock_create_server.assert_called_once_with(
        clients=["trainer"],
        persona="readonly",
        mode="progressive",
        instruction_tier="full",
        auth_provider=None,
    )
    mock_server.run.assert_called_once()


def test_serve_semantic_mode():
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "-m", "semantic"])

    mock_create_server.assert_called_once_with(
        clients=["trainer"],
        persona="readonly",
        mode="semantic",
        instruction_tier="full",
        auth_provider=None,
    )


def test_serve_rejects_invalid_mode():
    runner = CliRunner()
    result = runner.invoke(cli, ["serve", "--mode", "turbo"])
    assert result.exit_code == 2
    assert "invalid value" in result.output.lower()


# --- serve: config / env var fallback ---


@dataclass
class ConfigFallbackCase:
    name: str
    config_persona: str
    cli_args: list[str] = field(default_factory=lambda: ["serve"])
    expected_persona: str = ""

    def __post_init__(self):
        if not self.expected_persona:
            self.expected_persona = self.config_persona


@pytest.mark.parametrize(
    "test_case",
    [
        ConfigFallbackCase(
            name="no CLI flag falls back to config persona",
            config_persona="ml-engineer",
            cli_args=["serve"],
            expected_persona="ml-engineer",
        ),
        ConfigFallbackCase(
            name="CLI flag overrides config persona",
            config_persona="ml-engineer",
            cli_args=["serve", "--persona", "platform-admin"],
            expected_persona="platform-admin",
        ),
        ConfigFallbackCase(
            name="config defaults to readonly when config has readonly",
            config_persona="readonly",
            cli_args=["serve"],
            expected_persona="readonly",
        ),
    ],
)
def test_serve_persona_config_fallback(test_case):
    config = _make_default_config(persona=test_case.config_persona)
    mock_server, mock_create_server, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, test_case.cli_args)

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["persona"] == test_case.expected_persona


def test_serve_clients_config_fallback():
    config = _make_default_config(clients=["trainer", "optimizer"])
    mock_server, mock_create_server, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["clients"] == ["trainer", "optimizer"]


def test_serve_clients_cli_overrides_config():
    config = _make_default_config(clients=["trainer", "optimizer"])
    mock_server, mock_create_server, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--clients", "hub"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["clients"] == ["hub"]


def test_serve_transport_config_fallback():
    config = _make_default_config(transport="http")
    mock_server, _, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("transport") == "streamable-http"


def test_serve_mode_config_fallback():
    config = _make_default_config(mode="progressive")
    mock_server, mock_create_server, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["mode"] == "progressive"


def test_serve_mode_cli_overrides_config():
    config = _make_default_config(mode="progressive")
    mock_server, mock_create_server, modules_patch = _make_serve_mocks(config=config)

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--mode", "semantic"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["mode"] == "semantic"


# --- serve: auth token wiring ---


def test_serve_http_calls_build_auth_provider():
    """HTTP transport triggers build_auth_provider with config."""
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()
    fake_auth_mod = modules_patch["kubeflow_mcp.core.auth"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "http"])

    fake_auth_mod.build_auth_provider.assert_called_once()


def test_serve_auth_token_passed_to_create_server():
    """--auth-token with HTTP transport produces a non-None auth_provider."""
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()
    fake_auth_mod = modules_patch["kubeflow_mcp.core.auth"]
    fake_auth_mod.build_auth_provider.return_value = MagicMock(name="auth_provider")

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "http", "--auth-token", "secret123"])

    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["auth_provider"] is not None


def test_serve_http_refuses_to_start_with_bad_auth_config():
    """A rejected auth config stops the server with a readable error before it serves."""
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()
    fake_auth_mod = modules_patch["kubeflow_mcp.core.auth"]
    fake_auth_mod.build_auth_provider.side_effect = ValueError(
        "JWT auth needs an issuer and an audience"
    )

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        result = runner.invoke(cli, ["serve", "--transport", "http"])

    assert result.exit_code == 1
    assert "JWT auth needs an issuer and an audience" in result.output
    mock_create_server.assert_not_called()
    mock_server.run.assert_not_called()


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({}, id="jwks-only"),
        pytest.param({"KUBEFLOW_MCP_JWT_ISSUER": "https://idp.example.com"}, id="no-audience"),
        pytest.param({"KUBEFLOW_MCP_JWT_AUDIENCE": "kubeflow-mcp"}, id="no-issuer"),
        pytest.param({"KUBEFLOW_MCP_AUTH_TOKEN": "secret"}, id="api-key-does-not-cover-it"),
    ],
)
def test_serve_http_with_incomplete_jwt_env_exits_before_serving(monkeypatch, env):
    """Real config loading and auth: a JWKS URI without issuer and audience stops serve."""
    monkeypatch.setenv("KUBEFLOW_MCP_JWKS_URI", "https://idp.example.com/.well-known/jwks.json")
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    # Only config loading and auth run for real; the rest would change process-wide
    # logging, tracing and rate-limit state for later tests.
    with (
        patch("kubeflow_mcp.core.config._get_config_paths", return_value=[]),
        patch("kubeflow_mcp.core.logging.setup_logging", return_value=MagicMock()),
        patch("kubeflow_mcp.core.telemetry.setup_tracing", return_value=False),
        patch("kubeflow_mcp.core.resilience.configure_circuit_breaker"),
        patch("kubeflow_mcp.core.server.configure_resilience"),
        patch("kubeflow_mcp.core.server.create_server") as mock_create_server,
    ):
        result = CliRunner().invoke(cli, ["serve", "--transport", "http"])

    assert result.exit_code == 1
    assert "KUBEFLOW_MCP_JWT_ISSUER" in result.output
    assert "KUBEFLOW_MCP_JWT_AUDIENCE" in result.output
    mock_create_server.assert_not_called()


def test_serve_stdio_skips_auth_provider():
    """stdio transport does not call build_auth_provider."""
    mock_server, mock_create_server, modules_patch = _make_serve_mocks()
    fake_auth_mod = modules_patch["kubeflow_mcp.core.auth"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--transport", "stdio"])

    fake_auth_mod.build_auth_provider.assert_not_called()
    mock_create_server.assert_called_once()
    _, kwargs = mock_create_server.call_args
    assert kwargs["auth_provider"] is None


# --- serve: resilience wiring ---


def test_serve_calls_configure_resilience():
    """serve() wires rate limiter from config."""
    mock_server, _, modules_patch = _make_serve_mocks()
    fake_server_mod = modules_patch["kubeflow_mcp.core.server"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    fake_server_mod.configure_resilience.assert_called_once()


def test_serve_calls_configure_circuit_breaker():
    """serve() wires circuit breaker from config."""
    mock_server, _, modules_patch = _make_serve_mocks()
    fake_resilience_mod = modules_patch["kubeflow_mcp.core.resilience"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    fake_resilience_mod.configure_circuit_breaker.assert_called_once()


# --- serve: banner flag ---


def test_serve_no_banner_flag():
    """--no-banner passes show_banner=False to server.run."""
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve", "--no-banner"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("show_banner") is False


def test_serve_default_shows_banner():
    """Without --no-banner, show_banner=True."""
    mock_server, _, modules_patch = _make_serve_mocks()

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    _, kwargs = mock_server.run.call_args
    assert kwargs.get("show_banner") is True


def test_serve_calls_setup_tracing_with_config_endpoint():
    from kubeflow_mcp.core.config import ObservabilityConfig

    config = _make_default_config()
    config.observability = ObservabilityConfig(otel_endpoint="http://otel-collector:4318/v1/traces")
    mock_server, _, modules_patch = _make_serve_mocks(config=config)
    fake_telemetry_mod = modules_patch["kubeflow_mcp.core.telemetry"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(cli, ["serve"])

    fake_telemetry_mod.setup_tracing.assert_called_once_with(
        endpoint="http://otel-collector:4318/v1/traces"
    )


def test_serve_otel_endpoint_cli_overrides_config():
    from kubeflow_mcp.core.config import ObservabilityConfig

    config = _make_default_config()
    config.observability = ObservabilityConfig(otel_endpoint="http://old-endpoint:4318/v1/traces")
    mock_server, _, modules_patch = _make_serve_mocks(config=config)
    fake_telemetry_mod = modules_patch["kubeflow_mcp.core.telemetry"]

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        runner.invoke(
            cli,
            ["serve", "--otel-endpoint", "http://new-endpoint:4318/v1/traces"],
        )

    fake_telemetry_mod.setup_tracing.assert_called_once_with(
        endpoint="http://new-endpoint:4318/v1/traces"
    )


def test_serve_reports_invalid_log_level_cleanly():
    _, mock_create_server, modules_patch = _make_serve_mocks()
    setup_logging = modules_patch["kubeflow_mcp.core.logging"].setup_logging
    setup_logging.side_effect = ValueError("Invalid log level 'BOGUS'")

    with patch.dict(sys.modules, modules_patch):
        result = CliRunner().invoke(cli, ["serve"])

    assert result.exit_code == 1
    assert "Invalid log level 'BOGUS'" in result.output
    assert "Traceback" not in result.output
    mock_create_server.assert_not_called()


def test_serve_reports_config_value_errors_cleanly():
    _, mock_create_server, modules_patch = _make_serve_mocks()
    mock_load_config = modules_patch["kubeflow_mcp.core.config"].load_config
    mock_load_config.side_effect = ValueError("at least one client must be specified")

    with patch.dict(sys.modules, modules_patch):
        runner = CliRunner()
        result = runner.invoke(cli, ["serve"])

    assert result.exit_code == 1
    assert "at least one client must be specified" in result.output
    assert "Traceback" not in result.output
    mock_create_server.assert_not_called()


def test_serve_reports_invalid_clients_environment_cleanly(monkeypatch):
    monkeypatch.setattr(
        "kubeflow_mcp.core.config._find_config_file",
        lambda: None,
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["serve"],
        env={"KUBEFLOW_MCP_CLIENTS": ","},
    )

    assert result.exit_code == 1
    assert "at least one client must be specified" in result.output
    assert "Traceback" not in result.output


def test_clients_help_lists_pipelines_with_spacing():
    result = CliRunner().invoke(cli, ["serve", "--help"], terminal_width=200)

    assert "(trainer, spark, pipelines, optimizer, hub). Falls back" in result.output
