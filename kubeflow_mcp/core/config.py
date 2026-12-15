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

"""Configuration schema for kubeflow-mcp.

Supports configuration from:
1. Config file: ~/.kubeflow-mcp.yaml
2. Environment variables (override config file)
3. CLI arguments (override both)

Example config file (~/.kubeflow-mcp.yaml):

.. code-block:: yaml

        server:
            clients:
                - trainer
                - optimizer
            persona: ml-engineer
            transport: stdio

        auth:
            auth_token: my-secret-token   # simple API key (dev/staging)
            # OR for JWT:
            # jwks_uri: https://auth.example.com/.well-known/jwks.json
            # issuer: https://auth.example.com
            # audience: kubeflow-mcp

        authz:                        # per-caller authorization, needs JWT auth
            mode: sar                 # none (default) or sar
            # user_claim: sub
            # groups_claim: groups
            # username_prefix: ""     # as the API server's --oidc-username-prefix
            # groups_prefix: ""       # as the API server's --oidc-groups-prefix
            # cache_ttl: 30
            # pipelines: false        # true: check Pipelines tools as KFP multi-user does

        resilience:
            rate_limit: 10.0
            rate_capacity: 20.0
            cb_failure_threshold: 5
            cb_recovery_timeout: 30.0

        trainer:
            default_runtime: torch-distributed

        logging:
            level: INFO
            format: json

        observability:
            otel_endpoint: http://localhost:4318

Namespace restrictions are enforced via ``~/.kf-mcp-policy.yaml``
(``policy.namespaces``), not through server config.
"""

import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)


def _get_config_paths() -> list[Path]:
    """Config file locations, searched in order with project-local config first."""
    return [
        Path.cwd() / ".kubeflow-mcp.yaml",
        Path.home() / ".kubeflow-mcp.yaml",
        Path.home() / ".kubeflow-mcp.yml",
        Path.home() / ".config" / "kubeflow-mcp" / "config.yaml",
    ]


class ServerConfig(BaseModel):
    """Server configuration.

    Namespace restrictions are enforced via ``~/.kf-mcp-policy.yaml``
    (``policy.namespaces``), not here.
    """

    clients: list[str] = Field(default=["trainer"])
    persona: str = Field(default="readonly")
    transport: Literal["stdio", "http", "sse"] = Field(default="stdio")
    instruction_tier: Literal["full", "compact", "minimal"] = Field(default="full")
    mode: Literal["full", "progressive", "semantic"] = Field(default="full")


class TrainerConfig(BaseModel):
    """Trainer-specific configuration."""

    default_runtime: str | None = None
    default_namespace: str | None = None
    controller_namespace: str | None = None


class AuthConfig(BaseModel):
    """HTTP transport authentication configuration.

    Supports two modes:
    - **API key**: set ``auth_token`` for simple bearer token auth (dev/staging).
    - **JWT**: set ``jwks_uri``, ``issuer`` and ``audience`` (all three are
      required) for production JWT verification via FastMCP's ``JWTVerifier``.

    Ignored when ``transport=stdio`` (stdio inherits OS-level security).
    """

    auth_token: str | None = Field(default=None)
    jwks_uri: str | None = Field(default=None)
    issuer: str | None = Field(default=None)
    audience: str | None = Field(default=None)


class AuthzConfig(BaseModel):
    """Per-caller authorization with Kubernetes SubjectAccessReview (#565).

    With ``mode="sar"`` every tool call is checked as the caller before it runs, so a
    caller can only do what their own Kubernetes RBAC allows. Needs JWT auth: the
    caller's user and groups come from the verified token's claims. The prefixes match
    the API server's ``--oidc-username-prefix`` / ``--oidc-groups-prefix``.
    """

    # A misspelt key would silently keep a default, so unknown keys are an error.
    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "sar"] = Field(default="none")
    user_claim: str = Field(default="sub")
    groups_claim: str = Field(default="groups")
    username_prefix: str = Field(default="")
    groups_prefix: str = Field(default="")
    # Seconds a decision is reused for the same caller and permission; 0 turns it off.
    cache_ttl: float = Field(default=30.0, ge=0)
    # Also check Pipelines tool calls the way a multi-user Pipelines API server would
    # (#691). Off by default: single-user Pipelines has no RBAC for these checks to match.
    pipelines: bool = Field(default=False)


class SecurityConfig(BaseModel):
    """HTTP transport security (DNS rebinding protection).

    Validates the ``Host`` and ``Origin`` headers of incoming HTTP requests so a
    malicious web page cannot use DNS rebinding to reach a locally-bound server.
    Only applies to the ``http``/``sse`` transports; ``stdio`` has no HTTP surface.

    ``allowed_hosts``/``allowed_origins`` support an exact match or a ``:*`` port
    wildcard (e.g. ``localhost:*``). When left empty they default to loopback
    values (IPv4 ``127.0.0.1``, IPv6 ``[::1]``, and ``localhost``), which is
    correct for the default ``127.0.0.1`` bind used in dev and CI. IPv6 hosts
    must be given in bracketed form (e.g. ``[::1]:*``) to match the Host header.
    """

    enable_dns_rebinding_protection: bool = Field(default=True)
    allowed_hosts: list[str] = Field(default_factory=list)
    allowed_origins: list[str] = Field(default_factory=list)


class ResilienceConfig(BaseModel):
    """Rate limiter and circuit breaker tuning."""

    rate_limit: float = Field(default=10.0, gt=0, description="Requests/second refill rate")
    rate_capacity: float = Field(default=20.0, gt=0, description="Max burst capacity")
    cb_failure_threshold: int = Field(default=5, gt=0, description="Failures before circuit opens")
    cb_recovery_timeout: float = Field(
        default=30.0, ge=0, description="Seconds before half-open retry"
    )


class OptimizerConfig(BaseModel):
    """Optimizer-specific configuration."""

    default_algorithm: str = Field(default="random")
    max_trials: int = Field(default=10)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = Field(default="INFO")
    format: str | None = Field(default=None)


class ObservabilityConfig(BaseModel):
    """Observability configuration."""

    otel_endpoint: str | None = Field(default=None)


class Config(BaseModel):
    """Root configuration."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    authz: AuthzConfig = Field(default_factory=AuthzConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    resilience: ResilienceConfig = Field(default_factory=ResilienceConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)


def _find_config_file() -> Path | None:
    """Find the first existing config file."""
    for path in _get_config_paths():
        if path.exists():
            return path
    return None


def _load_yaml_config(path: Path) -> dict[str, Any]:
    """Load config from YAML file.

    An empty YAML document is treated as an empty configuration. Invalid YAML,
    unreadable files, and non-mapping roots raise an error so startup cannot
    silently proceed with defaults when a selected file is broken.
    """
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load a configuration file") from exc

    try:
        with path.open(encoding="utf-8") as f:
            content = f.read()
        data = yaml.safe_load(content)
        if data is None and yaml.compose(content) is not None:
            raise ValueError(
                f"Invalid configuration file '{path}': root must be a mapping, got NoneType"
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to load configuration file '{path}': {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid configuration file '{path}': root must be a mapping, "
            f"got {type(data).__name__}"
        )
    return data


def load_config(config_path: Path | None = None) -> Config:
    """Load configuration from file and environment variables.

    Priority (highest to lowest):
    1. Environment variables
    2. Specified config file
    3. Default config file locations
    4. Default values

    Args:
        config_path: Optional explicit path to config file

    Returns:
        Merged configuration
    """
    file_config: dict[str, Any] = {}

    # Load from file
    if config_path is not None:
        if config_path.exists():
            file_config = _load_yaml_config(config_path)
            logger.debug(f"Loaded config from {config_path}")
        else:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
    else:
        default_path = _find_config_file()
        if default_path is not None:
            file_config = _load_yaml_config(default_path)
            logger.debug(f"Loaded config from {default_path}")

    server_file = file_config.get("server", {})
    raw_clients = os.getenv(
        "KUBEFLOW_MCP_CLIENTS",
        ",".join(server_file.get("clients", ["trainer"])),
    )
    clients = [c.strip() for c in raw_clients.split(",") if c.strip()]
    if raw_clients.strip() and not clients:
        raise ValueError("at least one client must be specified")

    server = ServerConfig(
        clients=clients,
        persona=os.getenv(
            "KUBEFLOW_MCP_PERSONA",
            server_file.get("persona", "readonly"),
        ),
        transport=os.getenv(
            "MCP_TRANSPORT",
            server_file.get("transport", "stdio"),
        ),
        instruction_tier=os.getenv(
            "KUBEFLOW_MCP_INSTRUCTION_TIER",
            server_file.get("instruction_tier", "full"),
        ),
        mode=os.getenv(
            "KUBEFLOW_MCP_MODE",
            server_file.get("mode", "full"),
        ),
    )

    logging_file = file_config.get("logging", {})
    logging_config = LoggingConfig(
        level=os.getenv("LOG_LEVEL", logging_file.get("level", "INFO")),
        format=os.getenv("LOG_FORMAT", logging_file.get("format")),
    )

    observability_file = file_config.get("observability", {})
    observability = ObservabilityConfig(
        otel_endpoint=os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            observability_file.get("otel_endpoint"),
        )
    )

    trainer_file = file_config.get("trainer", {})
    trainer = TrainerConfig(
        default_runtime=trainer_file.get("default_runtime"),
        default_namespace=trainer_file.get("default_namespace"),
        controller_namespace=os.getenv(
            "KUBEFLOW_MCP_CONTROLLER_NAMESPACE",
            trainer_file.get("controller_namespace"),
        ),
    )

    optimizer_file = file_config.get("optimizer", {})
    optimizer = OptimizerConfig(
        default_algorithm=optimizer_file.get("default_algorithm", "random"),
        max_trials=optimizer_file.get("max_trials", 10),
    )

    auth_file = file_config.get("auth", {})
    auth = AuthConfig(
        auth_token=os.getenv("KUBEFLOW_MCP_AUTH_TOKEN", auth_file.get("auth_token")),
        jwks_uri=os.getenv("KUBEFLOW_MCP_JWKS_URI", auth_file.get("jwks_uri")),
        issuer=os.getenv("KUBEFLOW_MCP_JWT_ISSUER", auth_file.get("issuer")),
        audience=os.getenv("KUBEFLOW_MCP_JWT_AUDIENCE", auth_file.get("audience")),
    )

    authz_file = file_config.get("authz")
    if authz_file is None:
        authz_file = {}
    elif not isinstance(authz_file, dict):
        # `authz: []` or `authz: false` must not quietly turn authorization off.
        raise ValueError("Invalid authz config: the 'authz' section must be a mapping")
    try:
        authz = AuthzConfig(
            **{
                **authz_file,
                "mode": os.getenv("KUBEFLOW_MCP_AUTHZ", authz_file.get("mode", "none")),
            }
        )
    except ValidationError as e:
        raise ValueError(f"Invalid authz config: {e}") from e

    security_file = file_config.get("security", {})

    def _csv_env(name: str, file_default: list[str]) -> list[str]:
        raw = os.getenv(name)
        if raw is None:
            return list(file_default)
        return [item.strip() for item in raw.split(",") if item.strip()]

    dns_protect_env = os.getenv("KUBEFLOW_MCP_DNS_REBINDING_PROTECTION")
    security = SecurityConfig(
        enable_dns_rebinding_protection=(
            dns_protect_env.strip().lower() not in {"0", "false", "no", "off"}
            if dns_protect_env is not None
            else security_file.get("enable_dns_rebinding_protection", True)
        ),
        allowed_hosts=_csv_env(
            "KUBEFLOW_MCP_ALLOWED_HOSTS", security_file.get("allowed_hosts", [])
        ),
        allowed_origins=_csv_env(
            "KUBEFLOW_MCP_ALLOWED_ORIGINS", security_file.get("allowed_origins", [])
        ),
    )

    resilience_file = file_config.get("resilience", {})
    resilience = ResilienceConfig(
        rate_limit=float(
            os.getenv("KUBEFLOW_MCP_RATE_LIMIT", resilience_file.get("rate_limit", 10.0))
        ),
        rate_capacity=float(
            os.getenv("KUBEFLOW_MCP_RATE_CAPACITY", resilience_file.get("rate_capacity", 20.0))
        ),
        cb_failure_threshold=int(
            os.getenv(
                "KUBEFLOW_MCP_CB_FAILURE_THRESHOLD",
                resilience_file.get("cb_failure_threshold", 5),
            )
        ),
        cb_recovery_timeout=float(
            os.getenv(
                "KUBEFLOW_MCP_CB_RECOVERY_TIMEOUT",
                resilience_file.get("cb_recovery_timeout", 30.0),
            )
        ),
    )

    return Config(
        server=server,
        auth=auth,
        authz=authz,
        security=security,
        resilience=resilience,
        trainer=trainer,
        optimizer=optimizer,
        logging=logging_config,
        observability=observability,
    )


def get_config_path() -> Path | None:
    """Get the path to the active config file (if any)."""
    return _find_config_file()
