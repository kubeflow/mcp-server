# Agent-Facing Error Contract

How a failure reaches an MCP client, and what the client is expected to do with it.

**Reference:** [`kubeflow_mcp/common/types.py`](../../kubeflow_mcp/common/types.py) ·
[`kubeflow_mcp/common/constants.py`](../../kubeflow_mcp/common/constants.py) ·
[CONVENTIONS.md](../CONVENTIONS.md)

---

## What the contract covers

The contract covers every failure this server produces: errors a tool returns at
its own boundary, and errors the audit wrapper or `execute_tool` returns on a
tool's behalf. Those are the paths listed under
[Where the contract is produced](#where-the-contract-is-produced), and each one
is a `ToolError` dump.

It does not cover two full-mode failures that reach the client without a
structured body: arguments rejected by FastMCP schema validation before the tool
runs, and an exception a tool raises instead of returning a `ToolError`. Both
are described in [Errors without a structured body](#errors-without-a-structured-body)
below. The dynamic modes do not have this split: `execute_tool` performs the same
pydantic validation in-process (#484) and catches tool exceptions, so both come
back through the contract as `VALIDATION_ERROR` and `SDK_ERROR`.

## The shape

A failure covered by the contract is a `ToolError` dump:

```json
{
  "success": false,
  "error": "Invalid arguments for 'get_training_job': name: Field required",
  "error_code": "VALIDATION_ERROR",
  "details": null,
  "hint": "Call describe_tools(['get_training_job']) for the parameter schema, then retry with corrected arguments.",
  "tool": "get_training_job"
}
```

| Field | Guarantee |
|-------|-----------|
| `success` | Always `false` on failure. A client may branch on this field alone. |
| `error_code` | Stable. One of `ErrorCode`. This is the field to switch on. |
| `error` | Human-readable and safe. Free-form: never match on it. |
| `details` | Structured context. `exception_details()` output, or extra data such as `available`. |
| `hint` | Recovery guidance when the server has something useful to say. |
| `tool` | Set when a wrapper reports the failure, so the agent knows which call failed. |

The MCP result is also marked `isError: true`, so a client that only reads the
protocol-level flag still sees the failure. The fields above matter to clients
that read the structured body.

Stack traces never appear in `error`. At the default INFO level they do not
appear in the response at all. When the `kubeflow_mcp` logger is at DEBUG,
`exception_details()` adds `details["traceback"]`, and clients do receive it: this
applies to `execute_tool` the same as to every other tool boundary that returns
`details=exception_details(e)`, so do not run a server reachable by untrusted
clients at DEBUG. Separately, `execute_tool` logs a tool exception at WARNING with
`exc_info`, as [CONVENTIONS.md](../CONVENTIONS.md) asks for every tool boundary, so
the server log has the traceback at any level.

## Errors without a structured body

In full mode two different failures reach the client with the same protocol
shape: `isError: true`, no `structuredContent`, and a single text item. A
missing structured body alone therefore does not mean the input was invalid.

**Schema validation.** Every full-mode tool is registered with FastMCP, which
validates arguments against the tool's schema before dispatch. A call that fails
that check never reaches the tool or the audit wrapper. Calling
`get_training_job` without its required `name` returns:

```
isError:            true
structuredContent:  absent
content:            "1 validation error for call[get_training_job]
                     name
                       Missing required argument [type=missing_argument, ...]"
```

**Unhandled tool exception.** A tool that raises instead of returning a
`ToolError` is a server-side failure. The audit wrapper records it, counts it
against the breaker and re-raises, and FastMCP turns it into:

```
isError:            true
structuredContent:  absent
content:            "Error calling tool 'get_training_job': <exception message>"
```

**How a client should handle it.** The text is the only thing that separates the
two, so a client that sees `isError: true` with no structured body has to look at
it:

- Text starting with `N validation error(s) for call[<tool>]` is a schema
  rejection. Treat it as a caller error, equivalent to `VALIDATION_ERROR`:
  retrying unchanged fails the same way, and the text names the offending field.
- Anything else, including `Error calling tool '<tool>': ...`, is a server
  failure, not a caller error. Do not tell the agent to correct a request that
  may be valid. Treat it like `SDK_ERROR`: read the message, retry at most once
  after a back-off if it looks transient, and report it to the user if it fails
  again. After a non-idempotent write, check state first, as described in
  [Retriable is not the same as safe to repeat](#retriable-is-not-the-same-as-safe-to-repeat).

Both texts come from FastMCP, not from this server, so they are matched by
prefix only and the pinned FastMCP version is what keeps them stable.
`error_contract_test.py` calls both cases through an MCP client and fails if
either shape changes.

In short:

| Where it failed | `isError` | Structured body | `error_code` | Treat as |
|---|---|---|---|---|
| FastMCP schema validation, full mode | `true` | absent | none | caller error |
| Tool raised, full mode | `true` | absent | none | server failure, like `SDK_ERROR` |
| Tool, audit wrapper, or `execute_tool` | `true` | `ToolError` dump | one of `ErrorCode` | per the table below |

## The codes

| `error_code` | Means | What the agent should do |
|--------------|-------|--------------------------|
| `VALIDATION_ERROR` | The request is malformed or rejected by a guard | Correct the input and retry |
| `RESOURCE_NOT_FOUND` | The named Kubernetes resource does not exist | Pick another resource, or create it |
| `TOOL_NOT_FOUND` | The named tool is not registered on this server | Re-discover with the mode's discovery tool, which `hint` names |
| `PERMISSION_DENIED` | The persona or RBAC forbids the call | Ask the user for permission or a different persona |
| `QUOTA_EXCEEDED` | A cluster quota blocks the request | Reduce the request, or ask the user |
| `KUBERNETES_ERROR` | The Kubernetes API failed | Read `error` and `details` first: it can be an outage or a permission denial. Never retry unchanged in a loop |
| `SDK_ERROR` | The Kubeflow SDK or the wrapped tool raised | Read `error` and `details` first: it can be transient or bad input. Never retry unchanged in a loop |
| `TIMEOUT` | The operation did not finish in time | Back off and retry. After a non-idempotent write, check state first |
| `RATE_LIMITED` | The server's own rate limiter rejected the call | Back off and retry |
| `CIRCUIT_OPEN` | The breaker is open for this tool | Back off; it closes after the recovery timeout |

Three frozensets make that table executable: `RETRIABLE_ERROR_CODES` for the
rows where retrying unchanged can succeed, `CALLER_ERROR_CODES` for the rows
where it cannot, and `UNCLASSIFIED_ERROR_CODES` for codes that cover both.
`SDK_ERROR` is in the last one because `execute_tool` returns it for any
exception a tool raises, including a `ValueError` from bad input inside the
tool, and calling that retriable would send agents into retry loops.
`KUBERNETES_ERROR` is there too: `inspect_crd`, for example, returns it for every
API failure except a 404, so it can mean a refused connection or an RBAC denial.
`is_retriable_error(result, annotations)` is the one-call form. It returns
`False` for unclassified codes, and also applies the rule for repeating writes
below. A test asserts that every `ErrorCode` is in exactly one set.

The split is deliberately not the same as the breaker's notion of failure.
`is_infrastructure_error()` decides what trips the circuit and covers only
`KUBERNETES_ERROR`, `SDK_ERROR` and `TIMEOUT`: `RATE_LIMITED` and
`CIRCUIT_OPEN` are retriable by the client but must not themselves count as
failures, or the breaker would feed on its own output.

### Retriable is not the same as safe to repeat

`RETRIABLE_ERROR_CODES` says a failure is transient. It does not say that the
call had no effect:

- `RATE_LIMITED` and `CIRCUIT_OPEN` are returned before the tool runs, so that
  call changed nothing and can be repeated for any tool. They say nothing about
  an earlier attempt that failed with another code.
- `TIMEOUT` comes from inside the tool. A write may have been applied before the
  failure was reported, so repeating `create_pipeline_run` can start a second run.

The tool's existing annotations decide the second case. With `readOnlyHint` or
`idempotentHint` set to `true`, back off and retry. Otherwise, look for the
resource first with the matching `list_*` or `get_*` tool, and repeat the call
only if the first one had no effect. `is_retriable_error()` applies the same rule
and treats a tool without annotations as a non-idempotent write.

`SDK_ERROR` and `KUBERNETES_ERROR` are never retriable by code alone, but they are
just as ambiguous after a write: the training tools return `SDK_ERROR` when creating
a TrainJob times out. Check state before repeating that call too.

Full mode sends the annotations in `tools/list`. The dynamic modes do not expose
them, so there an agent should treat any call it made with `confirmed=True` as a
non-idempotent write. In every mode, a call with `confirmed=False` is only a
preview and can be repeated. `is_retriable_error()` does not see the arguments,
so it returns `False` for a preview that fails this way.

## Where the contract is produced

Tools return `ToolError(...).model_dump()` at their own boundary. Two wrappers
produce it on the tool's behalf:

| Path | Location | Code |
|------|----------|------|
| Rate limiter rejected the call | `_audit_wrap`, `core/server.py` | `RATE_LIMITED` |
| Breaker open for the tool | `_audit_wrap`, `core/server.py` | `CIRCUIT_OPEN` |
| Tool name not registered | `execute_tool`, `core/dynamic_tools.py` | `TOOL_NOT_FOUND` |
| Arguments fail pydantic validation | `execute_tool`, `core/dynamic_tools.py` | `VALIDATION_ERROR` |
| Breaker open inside `execute_tool` | `execute_tool`, `core/dynamic_tools.py` | `CIRCUIT_OPEN` |
| Wrapped tool raised | `execute_tool`, `core/dynamic_tools.py` | `SDK_ERROR` |
| Too many names for `describe_tools` | `core/dynamic_tools.py` | `VALIDATION_ERROR` |
| Query over `MAX_QUERY_LENGTH` | `find_tools`, `core/dynamic_tools.py` | `VALIDATION_ERROR` |

`kubeflow_mcp/core/error_contract_test.py` asserts the shape on each of these.

`describe_tools` is a partial exception by design. When some of the requested
names are unknown, the call itself succeeds and each unknown name gets an entry
`{"name": ..., "error": "Tool not found", "error_code": "TOOL_NOT_FOUND"}` in the
result list. Those entries carry `error_code` but not `success`, because they
are items of a successful response rather than a failed response. Do not add
`success: false` to them: a client reading the top level would then see a
failure where there is none.

### Hints name a tool the agent can call

The two dynamic modes register different meta-tools: `list_tools` and
`describe_tools` only in progressive, `find_tools` only in semantic. A hint is
useless if it names a tool the agent cannot call, so hints are built from the
mode recorded by `init_dynamic_tools()`, and a test runs every call a hint
suggests against that mode's meta-tools and asserts it succeeds. Naming a
registered tool is not enough: `find_tools` requires a query, so the semantic
hint is `find_tools(query="all")`, not `find_tools()`.

Semantic mode registers nothing that returns a parameter schema, so its
bad-argument hint points at the field named in the message instead of at
`describe_tools`.

## Adding a code

New codes are additive. A client that does not know a code must still be able
to act, so put it in exactly one of `RETRIABLE_ERROR_CODES`,
`CALLER_ERROR_CODES` or `UNCLASSIFIED_ERROR_CODES` and add a row above. The
contract test fails until the new code is classified. Removing or renaming a code breaks every
agent that branches on it and needs maintainer approval, the same as a tool
rename.
