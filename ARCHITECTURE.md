# Architecture Overview

This document describes the current Kubeflow MCP Server architecture.

For the phased delivery plan, see [ROADMAP.md](ROADMAP.md).
For contributing guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Current Architecture

### What ships today

```
IDE (Cursor · Claude Code · VSCode)
Orchestrator Agent
         │
         │  stdio  │  Streamable HTTP  │  SSE (legacy)
         ▼
┌────────────────────────────────────────────-─┐
│  kubeflow-mcp serve  (FastMCP)               │
│                                              │
│  Auth          Bearer token · JWT (JWKS)     │
│  Policy        Persona-based tool filter     │
│  Tool modes    full · progressive · semantic │
│  Resilience    Rate limiter · Circuit breaker│
│  Health        /health · /ready              │
│  Security      Input validation · masking    │
└──────────────────────┬──────────────────────-┘
                       │  Kubeflow SDK
                       ▼
               Trainer (23 tools incl. health) · Pipelines (14 tools)
               Spark Connect (5 tools) · Katib Optimizer client (17 tools) · Hub stub
                       │
                       ▼
               Kubernetes / Kubeflow services
               │
               Infrastructure
               Local · Kind · OpenShift · EKS · GKE
```

### Repository Map

```text
.github/                         # CI workflows and issue/PR templates
docs/                            # Architecture, design, and skills documentation
examples/                        # Kubernetes, agent, and observability deployments
tests/                           # Integration, E2E, conformance, and shared test helpers
kubeflow_mcp/                    # Main Python package; unit tests are co-located
├── cli.py                       # Click CLI entry point
├── __main__.py                  # python -m kubeflow_mcp
├── common/                      # Shared constants, types, and utilities
├── core/                        # MCP server runtime
│   ├── server.py                # FastMCP factory, client loading, and tool wrapping
│   ├── auth.py                  # Bearer token and JWT authentication for HTTP
│   ├── policy.py                # Personas and policy-based filtering
│   ├── security.py              # Input validation, masking, and namespace checks
│   ├── resilience.py            # Rate limiter and circuit breaker
│   ├── dynamic_tools.py         # Full, progressive, and semantic tool modes
│   ├── health.py                # Health tools and HTTP health endpoints
│   ├── telemetry.py             # Optional OpenTelemetry tracing
│   ├── middleware.py            # Audit identity context
│   ├── config.py                # CLI, environment, and file configuration
│   ├── logging.py               # Structured logging
│   └── resources.py             # MCP resource registration
├── trainer/                     # Trainer client and agent guidance
│   ├── api/                     # Planning, discovery, training, monitoring, lifecycle
│   ├── constants/               # Trainer constants
│   ├── types/                   # Trainer types
│   └── resources/               # Agent guidance in Markdown
├── pipelines/                   # Kubeflow Pipelines client
├── optimizer/                   # Katib hyperparameter optimization client
├── spark/                       # Spark Connect client
└── hub/                         # Model Registry client stub
```

### Core Components

| Component | Role |
| --- | --- |
| MCP runtime | Loads configured clients, registers tools and resources, applies policies, and wraps tool calls with audit and resilience handling |
| Client modules | Adapt Trainer, Pipelines, Katib, and Spark SDK operations into MCP tools; Hub is a stub |
| Dynamic tool modes | Expose tools directly or through progressive and semantic discovery |
| Health and telemetry | Provide health and readiness endpoints, structured logs, and optional OpenTelemetry traces |

### Integrations and Deployment

| Area | Current integration |
| --- | --- |
| MCP transports | stdio and Streamable HTTP; legacy SSE remains supported |
| Kubeflow services | Trainer, Pipelines, Katib, and Spark APIs through Kubeflow SDK clients |
| Model and dataset discovery | Hugging Face Hub lookups for model validation and suggestions |
| Trace export | OTLP/HTTP to a configured OpenTelemetry Collector or backend |
| Deployment examples | Kustomize examples for Kubernetes, KAgent, agentgateway, and observability |

Client installation extras and setup details are documented in the [README](README.md).

---

## Roadmap

Planned capabilities and delivery status are tracked in the [roadmap](ROADMAP.md).

---

## Security Model

For vulnerability reporting and disclosure, see [SECURITY.md](SECURITY.md).

### Trust Boundaries

```
AI Agent (Claude, Cursor, etc.)
    │
    ▼
MCP Server process  ← YOU ARE HERE (kubeflow-mcp)
    │
    ▼
               Kubeflow SDK clients (Trainer, Pipelines, Katib, Spark)
    │
    ▼
Kubernetes API Server (RBAC enforced)
```

### What the MCP Server Controls

- **Persona-based tool filtering** — restricts which tools are visible to the AI agent (default: `--persona readonly`, which hides all write tools)
- **Policy file** — `~/.kf-mcp-policy.yaml` can further restrict tools and namespaces. A policy file that exists but cannot be loaded (for example a YAML syntax error) stops the server instead of being ignored, so a typo never silently removes restrictions. The same applies to a file that parses but has the wrong shape, such as `deny: risk:destructive` written as a single string instead of a list. An empty section (`policy:`, `deny:`, `personas:`) means the same as leaving it out
- **Confirm gate** — mutating tools preview by default and execute with `confirmed=True`; the server does not enforce that a preview came first (see [mutation safety](docs/design/mutation-safety.md))
- **Training script execution** — AST checks reject known unsafe constructs but are not a sandbox; accepted scripts run with the training Pod's privileges
- **Runtime package inspection** — `get_runtime(include_packages=True)` creates a temporary Pod without a confirmation parameter; persona, policy, and namespace checks still apply
- **Input validation** — K8s name format, CPU/memory format, resource limits, training parameter bounds (batch_size, epochs, nodes, GPU count, LoRA rank, script size, package count)
- **Namespace restrictions** — policy enforcement on both lifecycle and training tools (training tools use per-call `TrainerClient` with `KubernetesBackendConfig(namespace=...)`)
- **Error sanitization** — stack traces are only included in error responses when the logger is at DEBUG level; production responses contain error messages only
- **External API hardening** — HuggingFace Hub calls use a 10s timeout and model ID format validation (`org/model` regex) to prevent SSRF; malformed model IDs return suggestions via `huggingface_hub.list_models` (best-effort, degrades gracefully on network failure)
- **Thread safety** — `RateLimiter` uses `threading.Lock`; policy cache uses `functools.lru_cache` (GIL-safe); policy reload uses a dedicated `threading.Lock`
- **Audit logging** — every tool call is logged with masked parameters, duration, and correlation ID; log buffer redacts sensitive patterns (tokens, passwords, credentials) before storage
- **Observability** — opt-in OpenTelemetry tracing via `--otel-endpoint` or `OTEL_EXPORTER_OTLP_ENDPOINT`. Each tool call emits a span with `tool.args_preview` (masked, truncated to 300 chars), persona, correlation ID, MCP session/request IDs, and error status. OTLP exporter uses a 2s timeout to avoid blocking tool calls. Tracing is no-op when OTel packages are not installed

### What the MCP Server Does NOT Control

- **Kubernetes RBAC** — all tool calls use the server process Kubeconfig / ServiceAccount; per-caller Kubernetes authorization is planned in [Phase 3](ROADMAP.md#phase-3-ecosystem-and-platform-readiness-planned)
- **Network security** — TLS, ingress, and API gateway configuration are infrastructure concerns
- **Secret management** — the server does not store credentials; it reads Kubeconfig from the environment

Deployment manifests and operational guidance are maintained in the [examples directory](examples/).

### Resilience

All tool calls pass through a rate limiter and per-tool circuit breakers:

- **Rate limiter** (token bucket): prevents runaway agent loops. Configurable via `KUBEFLOW_MCP_RATE_LIMIT` (default 10 req/s) and `KUBEFLOW_MCP_RATE_CAPACITY` (default 20 burst).
- **Circuit breaker** (per-tool): trips on repeated K8s/SDK infrastructure errors (not validation errors). Auto-recovers after `KUBEFLOW_MCP_CB_RECOVERY_TIMEOUT` (default 30s). Prevents cascading failures when the K8s API is degraded.
- **Retry with backoff**: exponential backoff with jitter for transient failures (sync and async variants available).

## Glossary

| Term | Definition |
|------|------------|
| **MCP** | Model Context Protocol — open standard for exposing tools and resources to AI agents |
| **FastMCP** | Python MCP server framework used as the serving layer |
| **TrainJob** | Kubeflow Trainer v2 CRD representing a distributed training job |
| **ClusterTrainingRuntime** | Cluster-scoped CRD defining the runtime environment (images, backend, defaults) |
| **`full` mode** | All tools exposed directly; highest token cost, best for capable cloud models |
| **`progressive` mode** | 3 meta-tools (`list_tools` → `describe_tools` → `execute_tool`); lower initial token cost |
| **`semantic` mode** | 2 meta-tools (`find_tools` → `execute_tool`) using NL embeddings with keyword fallback |
| **confirm gate** | Mutating tools return a preview with `confirmed=False`; execute only with `confirmed=True` |
| **persona** | Server-side role filter restricting which tools are visible to a caller |
| **agentgateway** | External gateway used in examples for MCP routing, policy, and observability; federation remains an optional deployment path |
| **KEP-936** | Kubeflow Enhancement Proposal defining this MCP server |
