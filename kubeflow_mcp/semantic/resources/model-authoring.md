# Authoring `SemanticModel` resources

A `SemanticModel` (`semantic.ossie.io/v1alpha1`) separates the portable Apache Ossie
definition (`ossie`) from operator-specific extensions (`connection`, `governance`,
`views`, `joins`, `metric_constraints`). Keep operator extensions outside `ossie` so
the model round-trips cleanly with `ossiectl`.

## Required sections

- `connection`: pins bare dataset sources to a query-engine catalog and database:
  ```json
  {"catalog": "iceberg", "database": "retail_db", "viewDatabase": "semantic_views"}
  ```
- `ossie`: Apache Ossie semantic model entry with `name` and non-empty `datasets`
  (each with `name` and `source`), plus optional `fields`, `relationships`, and `metrics`:
  ```json
  {
    "name": "retail",
    "description": "Retail revenue and order metrics",
    "datasets": [
      {
        "name": "orders",
        "source": "orders",
        "primary_key": ["order_id"],
        "fields": [
          {
            "name": "order_date",
            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "order_date"}]},
            "dimension": {"is_time": true}
          },
          {
            "name": "amount",
            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "amount"}]}
          }
        ]
      }
    ],
    "metrics": [
      {
        "name": "total_revenue",
        "description": "Sum of completed order amounts",
        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(orders.amount)"}]}
      }
    ]
  }
  ```

## Optional operator extensions

- `governance`: compile-time role policies (`defaultRole`, `roles` with `allowMetrics`,
  `denyFields`, `rowFilters`) and optional `external` authorization (`{"providerRef": "..."}`).
- `views`: governed SQL views materialized by the operator in `connection.viewDatabase`.
- `joins`: per-relationship join-type overrides (default is `INNER`).
- `metric_constraints`: restrict which dimensions a metric may be grouped by.

## Reconciliation lifecycle

After `create_semantic_model(..., confirmed=True)`, the operator runs:
`Validated` → `Compiled` → `DriftDetected` check → `Published` (ConfigMap) → `ViewsReady`.
Follow progress with `get_semantic_model(name)` and `check_semantic_drift(name)`.
