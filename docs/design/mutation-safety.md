# Mutation authorization and safety model

This document describes the safeguards for tools that change cluster state across all clients.
It covers current behavior, requirements for new mutating tools, and gaps that need follow-up.

See also: [CONVENTIONS.md](../CONVENTIONS.md) for module layout and naming,
[`core/policy.py`](../../kubeflow_mcp/core/policy.py) and
[`core/security.py`](../../kubeflow_mcp/core/security.py).

## Current mutating tools

Each client applies the shared checks below, with these tool-specific exceptions:

### Trainer

| Tool | Persona | Ownership | Preview | Destructive |
|---|---|---|---|---|
| `fine_tune` | data-scientist | Creates and adds MCP label | `PreviewResponse` | No |
| `run_custom_training` | data-scientist | Creates and adds MCP label | `PreviewResponse` | No |
| `run_container_training` | ml-engineer | Creates and adds MCP label | `PreviewResponse` | No |
| `update_training_job` | ml-engineer | Required unless platform-admin | `PreviewResponse` | No |
| `delete_training_job` | data-scientist | Required unless platform-admin | `PreviewResponse` | Yes |
| `create_runtime` | platform-admin | Cluster-scoped | Legacy `ToolResponse` | No |
| `patch_runtime` | platform-admin | Cluster-scoped | Legacy `ToolResponse` | No |
| `delete_runtime` | platform-admin | Cluster-scoped | Legacy `ToolResponse` | Yes |

### Pipelines

| Tool | Persona | Ownership | Preview | Destructive |
|---|---|---|---|---|
| `create_pipeline_run` | data-scientist | Creates; KFP runs take no labels | `PreviewResponse` | No |
| `stop_pipeline_run` | ml-engineer | KFP runs carry no MCP label | `PreviewResponse` | Yes |
| `retry_pipeline_run` | ml-engineer | KFP runs carry no MCP label | `PreviewResponse` | No |
| `create_experiment` | data-scientist | Creates; returns an existing one unchanged | `PreviewResponse` | No |
| `delete_experiment` | platform-admin | KFP experiments carry no MCP label | `PreviewResponse` | Yes |
| `create_pipeline` | ml-engineer | Existing names get a new version | `PreviewResponse` | No |
| `delete_pipeline` | platform-admin | KFP pipelines carry no MCP label | `PreviewResponse` | Yes |

### Katib Optimizer

| Tool | Persona | Ownership | Preview | Destructive |
|---|---|---|---|---|
| `create_hpo_experiment` | data-scientist | Creates and adds MCP label | `PreviewResponse` | No |
| `create_hpo_experiment_from_spec` | ml-engineer | Creates and adds MCP label | `PreviewResponse` | No |
| `delete_hpo_experiment` | data-scientist | Required unless platform-admin | `PreviewResponse` | Yes |
| `update_hpo_experiment` | ml-engineer | Required unless platform-admin | `PreviewResponse` | Yes |

### Spark

| Tool | Persona | Ownership | Preview | Destructive |
|---|---|---|---|---|
| `create_spark_session` | data-scientist | Creates and adds MCP label | `PreviewResponse` | No |
| `delete_spark_session` | data-scientist | Required unless platform-admin | `PreviewResponse` | Yes |

KFP runs have no labels the server can set, so `stop_pipeline_run` and `retry_pipeline_run`
cannot check MCP ownership. They sit at `ml-engineer` instead of `data-scientist`, and their
previews say they act on any run in the namespace.

`create_pipeline` compiles agent-written code, and KFP runs the `@dsl.pipeline` body
while compiling. The tool checks the code's AST before anything runs (only `kfp` /
`typing` imports, literal constants, components and component calls in the pipeline
body), compiles in a separate `python -I` process with a stripped environment and a
timeout, and only then uploads. It sits at `ml-engineer` because a name that already
exists gets a new version, whoever registered it.

## Mutation request flow

This is the intended order for a mutating call. The known gaps below describe the places
where current behavior differs from these requirements.

The authorization checks (exposure, namespace policy and ownership) fail closed: if they
cannot decide, the call is refused.

1. **Exposure.** The tool is only registered if the persona allows it
   (`get_allowed_tools`), the policy file's `allow`/`deny` keep it
   (`apply_policy_filters`), and `read_only` is off. Under `read_only`, any tool without
   `readOnlyHint: True` is removed, so a new tool with no annotations is hidden rather
   than exposed.
2. **Input validation.** Names, image references, resources and similar inputs are
   checked before any Kubernetes call and return `VALIDATION_ERROR`.
3. **Namespace policy.** Namespaced tools call `check_namespace_allowed()`. An omitted
   namespace is resolved to the effective default and checked too, so the implicit
   default cannot bypass the allowlist.
4. **Ownership.** For tools that change an existing namespaced resource, non-admin
   personas may only act on resources that carry the MCP managed label
   (`_require_mcp_ownership`). A missing resource is `RESOURCE_NOT_FOUND`; an unmanaged
   one is `VALIDATION_ERROR`. If ownership cannot be read, the call is refused.
5. **Confirm gate.** With `confirmed=False` (the default) the tool returns a preview and
   changes nothing. Only `confirmed=True` executes. Steps 1 to 4 run before the preview,
   so a preview means those checks passed when it was generated. The confirmed call can
   still be refused later, for example by RBAC or an admission policy (see below), or
   because the resource changed in between.
6. **Execution and audit.** Every call is wrapped by `_audit_wrap`: rate limit, circuit
   breaker, an audit log entry with masked parameters, and a trace span. Kubernetes errors
   are returned as `ToolError` with an `error_code`, never as a traceback.

The Kubernetes API is the final authority. RBAC or an admission policy can still deny a
call that passed the checks above, and that denial should be reported as
`PERMISSION_DENIED`, not as a generic error.

## Requirements for new mutating tools

- **Preview and confirmation:** Accept `confirmed: bool = False` and return a `PreviewResponse`
  when false. State what will change and, for deletes, what depends on the resource.
- **Validation and authorization:** Run input validation, namespace checks and ownership checks
  before building the preview.
- **Tool annotations:** Set `readOnlyHint: False`. For unrecoverable deletes or overwrites, also
  set `destructiveHint: True`, add `[DESTRUCTIVE]` to the description and register the tool in
  `DESTRUCTIVE_TOOLS`.
- **Persona access:** Add the tool to the lowest suitable persona in `core/policy.py` and extend
  the persona matrix tests.
- **Resource ownership:** Label created resources with `MCP_MANAGED_LABEL`. Check ownership before
  changing or deleting existing resources, unless the tool is platform-admin only.
- **Audit safety:** Never log raw arguments. `_audit_wrap` masks logged values; do not add logging
  for secrets, tokens or full specs.
- **Retries:** Do not retry a mutation automatically. A retry can overwrite someone else's change.

## Known gaps and follow-ups

- **Training job name validation follows namespace policy.** `run_custom_training` and
  `run_container_training` validate other inputs, check namespace policy, and then validate the
  optional job name. A disallowed namespace can therefore return `PERMISSION_DENIED` before an
  invalid name returns `VALIDATION_ERROR`, despite the names-first order described above.
- **Confirmation is not tied to a prior preview.** The gate is checked per call, but the server
  cannot tell whether a preview was shown. In [#311](https://github.com/kubeflow/mcp-server/issues/311),
  a 3B model called `delete_training_job(..., confirmed=True)` first in 5 of 5 runs, and the server
  executed it as designed. Options include a short-lived preview token or native MCP elicitation
  (ROADMAP Phase 3). A token changes tool schemas and needs maintainer agreement. Tracked in
  [#433](https://github.com/kubeflow/mcp-server/issues/433), which needs a decision and an owner.
- **`patch_runtime` is not marked destructive.** A bad patch can break every job that uses the
  runtime. The confirmed call uses the current `resourceVersion` to protect the write from
  concurrent changes, but the preview does not include that version. Changes between preview and
  confirmation therefore go undetected and the patch is merged into the current runtime.
  [#422](https://github.com/kubeflow/mcp-server/pull/422) proposes returning the preview version
  and reporting stale updates as conflicts.
- **Runtime previews use legacy `ToolResponse`.** `create_runtime`, `patch_runtime` and
  `delete_runtime` return `{"action": "preview"}` instead of `PreviewResponse`, so clients must
  special-case them. Changing the response shape needs a deprecation note.
- **Progressive and semantic audits name the meta-tool.** A mutation through `execute_tool` is
  logged with `tool: "execute_tool"`; the actual tool name appears only inside `parameters`.
  Logging the inner tool name would make audits easier to search.
- **Persona state is process-global.** `get_effective_persona()` reads a global value set at
  startup, which matters to ownership checks when several servers share a process.
  [#348](https://github.com/kubeflow/mcp-server/pull/348) scopes it per server.

Track each follow-up before implementation so its behavior change can be discussed separately.
