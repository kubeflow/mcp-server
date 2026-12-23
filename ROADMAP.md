# Kubeflow MCP Server ROADMAP

This roadmap tracks the current delivery plan for the Kubeflow MCP Server, based on
[KEP-936](https://github.com/kubeflow/community/tree/master/proposals/936-kubeflow-mcp-server).
Phase names and sequencing have evolved from the original proposal.
It covers the MCP server runtime only; higher-level toolkits and marketplaces
(for example, a `kubeflow/ai-toolkit` repo) are considered under future scope.

## Roadmap Status

| Year | Phase | Status | Scope |
| --- | --- | --- | --- |
| 2026 | Phase 1: Foundation | Complete in 0.1.1 | Core server, safety, personas, and Trainer tools |
| 2026 | Phase 2: Production readiness and integrations | Complete in 0.2.1 | Release infrastructure, quality, observability, and clients |
| 2027 | Phases 3-5 | Planned | Ecosystem integrations, advanced training, and interoperability |

## 2027: Planned Work

This section tracks planned work following the 0.2.1 release. Phases 3-5 are planned.

### Phase 3: Ecosystem and Platform Readiness (Planned)

- **Agent skills catalog and marketplace**
  - [ ] Populate the skill catalog and serve Kubeflow workflows through the final [SEP-2640 Skills extension](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/seps/2640-skills-extension.md): [#184](https://github.com/kubeflow/mcp-server/issues/184).
  - [ ] Choose an implementation compatible with SEP-2640 and the project's Python 3.10 support ([#184](https://github.com/kubeflow/mcp-server/issues/184)).
  - [ ] Distribute canonical Kubeflow skills through supported agent marketplaces and document installation paths for other clients ([#467](https://github.com/kubeflow/mcp-server/issues/467)).
- **Additional Kubeflow clients**
  - [ ] **Hub / Model Registry:** model registration, promotion, lineage tracking, and comparison ([#181](https://github.com/kubeflow/mcp-server/issues/181)).
  - [ ] **MLflow:** explore MCP workflows for experiment tracking and workspace-aware MLflow operations with the [Kubeflow MLflow Integration](https://github.com/kubeflow/mlflow-integration) ([kubeflow/sdk#63](https://github.com/kubeflow/sdk/issues/63)).
  - [ ] **Spark:** add batch and scheduled job lifecycle tools and expose runtime metrics as SDK support lands ([#331](https://github.com/kubeflow/mcp-server/issues/331), [kubeflow/sdk#1050](https://github.com/kubeflow/sdk/issues/1050), [kubeflow/sdk#689](https://github.com/kubeflow/sdk/issues/689)).
  - [ ] **Spark integrations:** support selected external storage and compute frameworks as SDK capabilities mature ([kubeflow/sdk#470](https://github.com/kubeflow/sdk/issues/470)).
  - [ ] **Semantic Operator:** manage SemanticModel resources and expose governed metric discovery ([#751](https://github.com/kubeflow/mcp-server/issues/751)).
  - [ ] **KServe:** evaluate model serving workflows from registered Kubeflow models to InferenceService deployment ([#403](https://github.com/kubeflow/mcp-server/issues/403)).
  - [ ] **Notebooks:** add MCP support for interactive JupyterLab Workspaces and Kale pipeline generation, using the Pipelines client for compiled output ([#835](https://github.com/kubeflow/mcp-server/issues/835)); coordinate SparkClient notebook workflows ([kubeflow/sdk#471](https://github.com/kubeflow/sdk/issues/471)). Track editor extensions and ChatOps separately.
- **Client compatibility**
  - [ ] Check that required Kubeflow control-plane components and versions are available before using their SDK clients ([kubeflow/sdk#221](https://github.com/kubeflow/sdk/issues/221)).
- **Quality and evaluation**
  - [ ] Expand core unit coverage and close remaining test gaps ([#67](https://github.com/kubeflow/mcp-server/issues/67), [#661](https://github.com/kubeflow/mcp-server/issues/661)).
  - [ ] Add token-usage benchmarks for each tool loading mode. The existing benchmark suite reports latency percentiles ([#567](https://github.com/kubeflow/mcp-server/issues/567)).
  - [ ] Add deterministic golden-agent scenarios and routing checks, followed by nightly LLM-as-judge runs and on-demand release evaluations ([#516](https://github.com/kubeflow/mcp-server/issues/516), [#829](https://github.com/kubeflow/mcp-server/issues/829)).
  - [ ] Keep tool schema snapshots current and maintain protocol conformance as MCP evolves ([#539](https://github.com/kubeflow/mcp-server/issues/539), [#637](https://github.com/kubeflow/mcp-server/issues/637)).
- **Observability**
  - [ ] Add OpenTelemetry metrics and export them to a Prometheus-compatible backend. Current OTLP support exports traces ([#302](https://github.com/kubeflow/mcp-server/issues/302), [#303](https://github.com/kubeflow/mcp-server/issues/303), [#304](https://github.com/kubeflow/mcp-server/issues/304)).
  - [ ] Trace Kubernetes API calls made through the Kubeflow SDK while keeping credentials out of trace data ([#455](https://github.com/kubeflow/mcp-server/issues/455)).
  - [ ] Propagate trace context into TrainJobs for end-to-end workload traces ([kubeflow/sdk#446](https://github.com/kubeflow/sdk/issues/446), [#312](https://github.com/kubeflow/mcp-server/issues/312)).
- **Identity and safety**
  - [ ] Publish MCP Protected Resource Metadata and support OIDC discovery of JWKS for remote authorization; JWT verification already exists ([#830](https://github.com/kubeflow/mcp-server/issues/830)).
  - [ ] Enforce per-caller Kubernetes RBAC via `SubjectAccessReview` ([#565](https://github.com/kubeflow/mcp-server/issues/565)).
  - [ ] Add per-user rate limiting bucketed by the `sub` claim (`core/resilience.py`) ([#727](https://github.com/kubeflow/mcp-server/issues/727)).
  - [ ] Define stable, structured tool errors and improve readiness diagnostics for missing APIs, CRDs, and permissions ([#309](https://github.com/kubeflow/mcp-server/issues/309), [#308](https://github.com/kubeflow/mcp-server/issues/308)).
  - [ ] Report Kubernetes resource-version conflicts with safe retry guidance for concurrent mutations ([#313](https://github.com/kubeflow/mcp-server/issues/313)).
  - [ ] Let Trainer workflows reference Kubernetes Secrets for training credentials instead of passing secret values through tool arguments ([#581](https://github.com/kubeflow/mcp-server/issues/581)).
  - [ ] Decide how to enforce preview and user approval before confirmed destructive operations ([#433](https://github.com/kubeflow/mcp-server/issues/433)).

### Phase 4: Advanced Training and Workload Operations (Planned)

- **Training progress and recovery**
  - [ ] Add checkpoint save and restore for interrupted training runs ([KEP-2777](https://github.com/kubeflow/trainer/issues/2777)).
  - [ ] Expand training monitoring with task and event details, training-loop progress, and live metrics. Release 0.2.1 already reports per-step TrainJob status ([#310](https://github.com/kubeflow/mcp-server/issues/310), [#563](https://github.com/kubeflow/mcp-server/issues/563)).
- **Scheduling and capacity**
  - [ ] Add Kueue queue awareness for TrainJob admission, quota visibility, and queued-job status ([#301](https://github.com/kubeflow/mcp-server/issues/301)).
  - [ ] Check resource quotas before submitting training jobs ([#749](https://github.com/kubeflow/mcp-server/issues/749)).
  - [ ] Define requirements and an upstream dependency for dynamic job scaling before implementation.
- **Training workflows**
  - [ ] Add Katib trial ranking and comparison for hyperparameter optimization results ([#770](https://github.com/kubeflow/mcp-server/issues/770)).
  - [ ] Support workspace snapshots ([kubeflow/sdk#48](https://github.com/kubeflow/sdk/issues/48)).
  - [ ] Add first-class integrations and examples for TRL, Unsloth, and other LLM fine-tuning frameworks ([KEP-2839](https://github.com/kubeflow/trainer/issues/2839), [kubeflow/sdk#626](https://github.com/kubeflow/sdk/issues/626)).

### Phase 5: Interoperability and Deployment (Planned)

- **Agent interoperability**
  - [ ] Evaluate MCP Server Card support as the discovery proposal stabilizes.
  - [ ] Evaluate A2A interoperability against a concrete user need before adding a separate endpoint ([#183](https://github.com/kubeflow/mcp-server/issues/183)).
  - [ ] Evaluate tool-call signatures against an adopted MCP or ecosystem standard before implementation.
  - [ ] Add MCP elicitation when supported by target clients; retain two-phase confirmation for other clients ([#767](https://github.com/kubeflow/mcp-server/issues/767)).
- **Deployment and scaling**
  - [ ] Add a Helm chart, complete production packaging for the existing Kustomize deployment examples, and make stateless HTTP mode the default for horizontal scaling.
  - [ ] Support secure external Spark Connect endpoints and pluggable connection authentication as SDK support becomes available ([kubeflow/sdk#802](https://github.com/kubeflow/sdk/issues/802), [kubeflow/sdk#972](https://github.com/kubeflow/sdk/issues/972)).

## 2026: Delivered Through 0.2.1

### Phase 1: Foundation (Complete in 0.1.1)

- **MCP server foundation**
  - [x] FastMCP server and CLI with stdio and HTTP transports, MCP resources, and layered configuration.
  - [x] Full, progressive, and semantic tool modes to expose the server's tools at different levels of detail.
- **First Kubeflow client: Trainer workflows**
  - [x] Onboarded Kubeflow Trainer as the first client, with 23 tools for pre-flight planning, fine-tuning and custom/container training, runtime and job lifecycle, monitoring, and health.
- **Safety and operational controls**
  - [x] Readonly, data-scientist, ML engineer, and platform-admin personas with policy-based tool and namespace filtering.
  - [x] Input validation, secret masking, and audit logging for Trainer workflows.
  - [x] Bearer-token and JWT authentication, rate limiting, circuit breakers, timeouts, structured logs, and contextual error hints.

### Phase 2: Production Readiness and Integrations (Complete in 0.2.1)

- **Runtime and SDK compatibility**
  - [x] FastMCP 4 and MCP SDK v2 adoption, Kubeflow SDK 0.5 integration, and MCP Registry metadata.
- **New Kubeflow clients onboarded**
  - [x] Spark Connect client with 5 session tools.
  - [x] Pipelines client with 14 tools for pipeline and run lifecycle and experiment management.
  - [x] Katib Optimizer client with 17 hyperparameter optimization tools.
- **Release and security**
  - [x] PyPI release automation, Docker image builds, dependency and image security scans, release supply-chain checks, CI checks, and Kubernetes end-to-end tests.
- **Test and protocol quality**
  - [x] Unit and integration test suites, schema snapshot checks, MCP protocol conformance checks, safety judges, and latency benchmarks.
- **Observability and health**
  - [x] OpenTelemetry OTLP trace export, tool-call spans, trace IDs in logs, and an in-cluster Collector example.
  - [x] HTTP `/health` and `/ready` endpoints.
- **Trainer workflow improvements**
  - [x] Preview and confirmation for mutating tools, including Trainer job updates.
  - [x] Trainer improvements for per-step status, job pagination, incremental log polling, pod blockers, GPU allocation, resource previews, and ranked Hugging Face model suggestions.
- **Deployment examples and developer guidance**
  - [x] Kustomize examples for Kubernetes, KAgent, Agentgateway, and observability.
  - [x] Cursor and Claude Code setup guidance, security threat model, RBAC guidance, and hardening documentation.
  - [x] GitHub-hosted skill catalog skeleton for future Kubeflow workflow skills.

## Maturity

Confirm the server's approved status with the Kubeflow Steering Committee before claiming a
maturity level. The current [Kubeflow maturity policy](https://github.com/kubeflow/community/blob/master/subprojects/maturity_requirements.md)
uses Experimental, Incubating, Graduated, Deprecated, and Archived. Graduated status requires more
than completing Phase 2, including adoption by three companies, inclusion in the Kubeflow Community
Distribution, a defined feature lifecycle, and the OpenSSF Best Practices badge.

Individual APIs and features may have stability levels independent of the overall project status.

See also the [Kubeflow SDK ROADMAP](https://github.com/kubeflow/sdk/blob/main/ROADMAP.md)
for complementary SDK work that this MCP server depends on, and [ARCHITECTURE.md](ARCHITECTURE.md)
for planned architecture work.
