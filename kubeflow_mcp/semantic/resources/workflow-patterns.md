# Kubeflow Semantic Operator workflow patterns

How to use the `semantic` client tools end to end. Control-plane tools talk to
Kubernetes (`semantic.ossie.io/v1alpha1` `SemanticModel` CRs); query-plane tools
talk to the Semantic Server REST API when `KUBEFLOW_MCP_SEMANTIC_SERVER_URL` is set.

## Inspect models and check schema drift

```
list_semantic_models()                    # all models and health (ready, drifted, invalid, pending)
get_semantic_model("retail")              # datasets, metrics, governance, views, bindings, conditions
check_semantic_drift()                    # focused drift and failing-condition report
get_semantic_model_events("retail")       # operator reconciliation events
```

- A `drifted` model means the physical warehouse table schema changed underneath the
  semantic bindings; inspect `drifted_bindings` and update the model or table.
- An `invalid` model failed Apache Ossie validation, compilation, or governed view creation.

## Query certified metrics (never write raw SQL)

```
list_semantic_metrics("retail")           # ground business terms to certified metric names
list_semantic_dimensions("retail")        # find allowed group-by and time dimensions
preview_semantic_sql(                     # dry-run compile governed SQL without hitting the warehouse
    model="retail",
    metrics=["total_revenue"],
    dimensions=["store.region"],
    limit=10,
)
query_semantic_metric(                    # execute and return bounded rows + SQL provenance
    model="retail",
    metrics=["total_revenue"],
    dimensions=["store.region"],
    order_by=[{"field": "total_revenue", "direction": "desc"}, {"field": "store.region", "direction": "asc"}],
    limit=10,
)
```

- For Top-N queries, include every requested dimension in `order_by` after the metric
  so ties are deterministic.
- `query_semantic_metric` returns the compiled `sql`, `model_version`, and `request_hash`
  for provenance.

## Create, update, and delete SemanticModel CRs

```
create_semantic_model(name="retail", connection=..., ossie=...)                    # preview
create_semantic_model(name="retail", connection=..., ossie=..., confirmed=True)    # create
update_semantic_model(name="retail", views=[...])                                  # preview
update_semantic_model(name="retail", views=[...], confirmed=True)                  # patch
delete_semantic_model(name="retail")                                               # preview
delete_semantic_model(name="retail", confirmed=True)                               # delete
```

- Created models carry `kubeflow-mcp/managed-by=mcp`. Non-admin personas can only
  update or delete models created by `kubeflow-mcp`.
- Deleting a `SemanticModel` causes the operator to clean up its published ConfigMap
  and owned governed SQL views.
