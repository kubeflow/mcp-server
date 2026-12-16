# Kubeflow Semantic Operator troubleshooting

Error-to-fix reference for the `semantic` client tools.

| Symptom | Likely cause | Fix |
|---|---|---|
| `RESOURCE_NOT_FOUND` on `list_semantic_models` | `semanticmodels.semantic.ossie.io` CRD is not installed | Install Kubeflow Semantic Operator Helm chart on the cluster |
| Model health is `drifted` (`DriftDetected=True`) | Warehouse table columns changed under a bound dataset | Run `check_semantic_drift(name)` to see drifted bindings, then update the model or table |
| Model health is `invalid` (`Validated=False` or `Compiled=False`) | Invalid Ossie spec, cyclic join graph, or bad metric expression | Run `get_semantic_model_events(name)` and `get_semantic_model(name)` to read condition messages |
| `ViewsReady=False` | Operator engine user lacks DDL rights on `viewDatabase` | Check `get_semantic_model_events(name)` and grant view schema DDL permissions |
| `VALIDATION_ERROR` "was not created by kubeflow-mcp" | Non-admin tried to update or delete an unmanaged CR | Switch to `platform-admin` or manage the CR outside MCP |
| `VALIDATION_ERROR` "`KUBEFLOW_MCP_SEMANTIC_SERVER_URL` is not configured" | Query tool called without a configured Semantic Server URL | Set `KUBEFLOW_MCP_SEMANTIC_SERVER_URL` on the MCP server host |
| `PERMISSION_DENIED` (401/403) from Semantic Server | Missing/invalid JWT or role policy denies the metric/field | Set `KUBEFLOW_MCP_SEMANTIC_TOKEN` (JWT mode) or `KUBEFLOW_MCP_SEMANTIC_USER`/`ROLE` (header mode) |
| `VALIDATION_ERROR` (400) from Semantic Server | Metric/dimension constraint violation or bad filter | Ground names with `list_semantic_metrics` and `list_semantic_dimensions`, then test with `preview_semantic_sql` |

## Server configuration

| Variable | Purpose |
|---|---|
| `KUBEFLOW_MCP_SEMANTIC_NAMESPACE` | Optional default namespace for `SemanticModel` CR operations |
| `KUBEFLOW_MCP_SEMANTIC_SERVER_URL` | Optional Semantic Server REST base URL (`http`/`https`) for query tools |
| `KUBEFLOW_MCP_SEMANTIC_TOKEN` | Bearer JWT sent to the Semantic Server in JWT auth mode |
| `KUBEFLOW_MCP_SEMANTIC_USER` | Caller user sent via `X-Semantic-User` in header auth mode |
| `KUBEFLOW_MCP_SEMANTIC_ROLE` | Caller role sent via `X-Semantic-Role` in header auth mode |

## Known limitations

- Control-plane tools operate directly on `semantic.ossie.io/v1alpha1` `SemanticModel`
  CRs via Kubernetes `CustomObjectsApi` (no Python SDK dependency required).
- Query-plane results are bounded to at most 200 rows and 10,000 serialized characters
  per tool response.
- `--clients semantic` enables this Kubeflow Semantic Operator client module and is
  independent of `--mode semantic` (tool discovery mode).
