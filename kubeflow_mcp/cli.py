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

"""Kubeflow MCP Server CLI."""

import warnings
from contextlib import closing, suppress
from pathlib import Path

import click

from kubeflow_mcp import __version__

# Suppress pydantic warnings from fastmcp/mcp dependencies
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")


def _default_agent_log() -> Path:
    return Path.home() / ".kubeflow-mcp-agent.log"


@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """Kubeflow MCP Server - AI interface for Kubeflow Training."""
    pass


@cli.command()
@click.option(
    "--clients",
    "-c",
    default=None,
    help="Comma-separated client modules (trainer, spark, pipelines, optimizer, hub). "
    "Falls back to KUBEFLOW_MCP_CLIENTS env var, config file, then 'trainer'.",
)
@click.option(
    "--persona",
    "-p",
    default=None,
    help="Persona for tool filtering: readonly, data-scientist, ml-engineer, platform-admin, "
    "or a custom persona from the policy file. "
    "Falls back to KUBEFLOW_MCP_PERSONA env var, config file, then 'readonly'.",
)
@click.option(
    "--transport",
    "-t",
    default=None,
    type=click.Choice(["stdio", "http", "sse"]),
    help="MCP transport protocol ('sse' is deprecated, use 'http'). "
    "Falls back to MCP_TRANSPORT env var, config file, then 'stdio'.",
)
@click.option(
    "--log-level",
    "-l",
    default=None,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    help="Logging level. Falls back to LOG_LEVEL env var, config file, then 'INFO'.",
)
@click.option(
    "--mode",
    "-m",
    default=None,
    type=click.Choice(["full", "progressive", "semantic"]),
    help="Tool loading mode: full (all tools), progressive (hierarchical discovery), semantic (embedding search). "
    "Falls back to KUBEFLOW_MCP_MODE env var, config file, then 'full'.",
)
@click.option(
    "--log-format",
    default=None,
    type=click.Choice(["json", "console"]),
    help="Log format (auto-detects if not specified). Falls back to LOG_FORMAT env var, config file.",
)
@click.option(
    "--instruction-tier",
    default=None,
    type=click.Choice(["full", "compact", "minimal"]),
    help="Instruction verbosity: full (all guidance), compact (no resource refs), minimal (tool names only). "
    "Falls back to KUBEFLOW_MCP_INSTRUCTION_TIER env var, config file, then 'full'.",
)
@click.option(
    "--no-banner",
    is_flag=True,
    default=False,
    help="Hide FastMCP startup banner",
)
@click.option(
    "--auth-token",
    default=None,
    help="Bearer token for HTTP auth (dev/staging). "
    "Falls back to KUBEFLOW_MCP_AUTH_TOKEN env var, config file. "
    "Ignored for stdio transport.",
)
@click.option(
    "--otel-endpoint",
    default=None,
    help="OpenTelemetry OTLP HTTP endpoint for tracing. "
    "Falls back to OTEL_EXPORTER_OTLP_ENDPOINT env var, config file.",
)
def serve(
    clients: str | None,
    persona: str | None,
    transport: str | None,
    mode: str | None,
    log_level: str | None,
    log_format: str | None,
    instruction_tier: str | None,
    no_banner: bool,
    auth_token: str | None,
    otel_endpoint: str | None,
) -> None:
    """Start the MCP server.

    Options fall back to env vars / config file (~/.kubeflow-mcp.yaml) when
    not provided on the command line.  See ``kubeflow_mcp.core.config`` for the
    full precedence chain: CLI flag > env var > config file > built-in default.
    """
    from kubeflow_mcp.core.auth import build_auth_provider
    from kubeflow_mcp.core.config import load_config
    from kubeflow_mcp.core.logging import setup_logging
    from kubeflow_mcp.core.policy import PolicyFileError, get_allowed_tools
    from kubeflow_mcp.core.resilience import configure_circuit_breaker
    from kubeflow_mcp.core.server import configure_resilience, create_server
    from kubeflow_mcp.core.telemetry import setup_tracing

    try:
        cfg = load_config()
    except ValueError as e:
        raise click.ClickException(str(e)) from e

    clients = clients or ",".join(cfg.server.clients)
    persona = persona or cfg.server.persona
    # Checked here, whatever the source, so a typo from the env var or config file gets
    # the same usage error as --persona, and custom policy-file personas work from all three.
    # This is also the first read of the policy file, so a file that cannot be used stops
    # the server here with its message rather than a traceback.
    try:
        get_allowed_tools(persona)
    except PolicyFileError as e:
        raise click.ClickException(str(e)) from e
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="persona") from e
    transport = transport or cfg.server.transport
    mode = mode or cfg.server.mode
    instruction_tier = instruction_tier or cfg.server.instruction_tier
    log_level = log_level or cfg.logging.level
    log_format = log_format or cfg.logging.format

    if auth_token:
        cfg.auth.auth_token = auth_token
    if otel_endpoint:
        cfg.observability.otel_endpoint = otel_endpoint

    try:
        logger = setup_logging(level=log_level, format=log_format)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    tracing_enabled = setup_tracing(endpoint=cfg.observability.otel_endpoint)
    logger.info(
        "Starting kubeflow-mcp",
        extra={
            "clients": clients,
            "persona": persona,
            "transport": transport,
            "mode": mode,
            "instruction_tier": instruction_tier,
            "tracing_enabled": tracing_enabled,
        },
    )

    configure_resilience(
        rate_limit=cfg.resilience.rate_limit,
        rate_capacity=cfg.resilience.rate_capacity,
    )
    configure_circuit_breaker(
        failure_threshold=cfg.resilience.cb_failure_threshold,
        recovery_timeout=cfg.resilience.cb_recovery_timeout,
    )

    auth_provider = None
    http_middleware = None
    if transport != "stdio":
        try:
            auth_provider = build_auth_provider(cfg.auth)
        except ValueError as e:
            raise click.ClickException(str(e)) from e
        if auth_provider is None:
            logger.warning(
                "HTTP transport with no auth configured — server is open. "
                "Set --auth-token or KUBEFLOW_MCP_AUTH_TOKEN for bearer auth, "
                "or KUBEFLOW_MCP_JWKS_URI with KUBEFLOW_MCP_JWT_ISSUER and "
                "KUBEFLOW_MCP_JWT_AUDIENCE for JWT verification."
            )

        from starlette.middleware import Middleware

        from kubeflow_mcp.core.transport_security import (
            DNSRebindingProtectionMiddleware,
            build_transport_security_settings,
        )

        security_settings = build_transport_security_settings(cfg.security)
        if security_settings.enable_dns_rebinding_protection:
            http_middleware = [
                Middleware(
                    DNSRebindingProtectionMiddleware,
                    settings=security_settings,
                )
            ]
        else:
            logger.warning(
                "DNS rebinding protection is disabled — set "
                "KUBEFLOW_MCP_DNS_REBINDING_PROTECTION=true to re-enable it."
            )

    client_list = [c.strip() for c in clients.split(",") if c.strip()]
    if not client_list:
        raise click.ClickException("at least one client must be specified")
    server = create_server(
        clients=client_list,
        persona=persona,
        mode=mode,
        instruction_tier=instruction_tier,
        auth_provider=auth_provider,
    )

    show_banner = not no_banner
    if transport == "stdio":
        server.run(show_banner=show_banner)
    elif transport == "sse":
        logger.warning(
            "The SSE transport is deprecated and will be removed in a future release. "
            "Use --transport http (Streamable HTTP) instead."
        )
        server.run(transport="sse", show_banner=show_banner, middleware=http_middleware)
    else:
        server.run(
            transport="streamable-http",
            show_banner=show_banner,
            middleware=http_middleware,
        )


@cli.command()
def status() -> None:
    """Show server status and enabled tools."""
    from kubeflow_mcp.core.server import CLIENT_MODULES

    click.echo("Kubeflow MCP Server Status")
    click.echo("-" * 40)
    click.echo(f"Version: {__version__}")
    click.echo("\nAvailable clients:")
    for name, module_path in CLIENT_MODULES.items():
        try:
            import importlib

            module = importlib.import_module(module_path)
            info = getattr(module, "MODULE_INFO", {})
            status = info.get("status", "unknown")
            tools = len(getattr(module, "TOOLS", []))
            click.echo(f"  {name}: {status} ({tools} tools)")
        except ImportError:
            click.echo(f"  {name}: not installed")


@cli.command()
@click.option(
    "--provider",
    default="ollama",
    show_default=True,
    type=click.Choice(["ollama"]),
    help="Language model backend.",
)
@click.option("--model", default="qwen3:8b", show_default=True, help="Model with tool support.")
@click.option("--thinking", is_flag=True, help="Show the model's reasoning, if it supports it.")
@click.option(
    "--num-ctx",
    default=16384,
    show_default=True,
    type=click.IntRange(min=2048),
    help="Context window in tokens. Larger windows need more memory.",
)
@click.option("--clients", "-c", default=None, help="Client modules, as in 'serve'.")
@click.option("--persona", "-p", default=None, help="Persona, as in 'serve'.")
@click.option(
    "--mode",
    "-m",
    default=None,
    type=click.Choice(["full", "progressive", "semantic"]),
    help="Tool loading mode, as in 'serve'.",
)
@click.option(
    "--server-log",
    default=_default_agent_log,
    show_default="~/.kubeflow-mcp-agent.log",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    help="Append the server's logs, including the audit log, to this file.",
)
def agent(
    provider: str,
    model: str,
    thinking: bool,
    num_ctx: int,
    clients: str | None,
    persona: str | None,
    mode: str | None,
    server_log: Path,
) -> None:
    """Chat with an AI agent that uses the Kubeflow tools.

    Starts its own 'kubeflow-mcp serve', so personas, policy and audit logging apply.
    Every change is previewed and runs only after you approve it.
    """
    from kubeflow_mcp.agents.ollama import OllamaProvider
    from kubeflow_mcp.agents.provider import ProviderError
    from kubeflow_mcp.agents.session import (
        ServerError,
        ServerStartError,
        connect,
        serve_transport,
    )
    from kubeflow_mcp.agents.terminal import chat, printable

    try:
        # The audit log names jobs and tool arguments, so keep it private.
        server_log.touch(mode=0o600)
        if server_log == _default_agent_log():
            # touch() leaves an existing file's mode alone. A file the user chose, which
            # can be shared on purpose or be a device, keeps its mode.
            server_log.chmod(0o600)
        log_start = server_log.stat().st_size
    except OSError as e:
        raise click.ClickException(f"Cannot write the server log: {e}. Set --server-log.") from e

    options = {"clients": clients, "persona": persona, "mode": mode}
    try:
        with (
            closing(OllamaProvider(model, thinking=thinking, num_ctx=num_ctx)) as backend,
            connect(serve_transport(options, server_log)) as session,
        ):
            click.echo(f"Model: {model} at {backend.address}")
            chat(session, backend)
    except ServerStartError as e:
        reason = ""
        # A log that cannot be read must not hide that the server did not start.
        with suppress(OSError), server_log.open("rb") as log:
            log.seek(max(log_start, server_log.stat().st_size - 2000))
            reason = log.read().decode(errors="replace").strip()
        raise click.ClickException(f"{e}\n{printable(reason)}".strip()) from e
    except ServerError as e:
        raise click.ClickException(f"{e}\nThe server's log is in {server_log}") from e
    except ProviderError as e:
        raise click.ClickException(str(e)) from e


if __name__ == "__main__":
    cli()
