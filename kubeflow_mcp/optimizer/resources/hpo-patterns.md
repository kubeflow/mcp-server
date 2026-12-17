# HPO Workflow Patterns & Algorithm Selection

## Standard workflow

```
katib_pre_flight() → list_hpo_experiments() → create_hpo_experiment(confirmed=False)
                   → create_hpo_experiment(confirmed=True) → wait_for_hpo_experiment()
                   → get_best_trial()
```

### 1. Pre-flight

```
katib_pre_flight()
```

Verifies the Experiment CRD exists, the Katib controller pod is **Running and
Ready**, and reports whether the trainer client is loaded. If `blockers` is
non-empty, stop and surface them — creating an experiment against a broken
control plane produces an Experiment that is never reconciled.

### 2. Preview, then submit

`create_hpo_experiment` is two-phase. Call it with `confirmed=False` first, show
the returned `config` (the full Experiment manifest) to the user, and only then
re-call with `confirmed=True`.

```
create_hpo_experiment(
    name="lr-search",
    objective_metric="accuracy",
    objective_type="maximize",
    search_space={
        "lr": {"min": 0.001, "max": 0.1, "type": "loguniform"},
        "batch_size": {"choices": [16, 32, 64]},
    },
    algorithm="random",
    max_trial_count=12,
    parallel_trial_count=3,
    trial_template={
        "apiVersion": "trainer.kubeflow.org/v1alpha1",
        "kind": "TrainJob",
        "spec": {
            "runtimeRef": {"name": "torch-distributed"},
            "trainer": {
                "image": "my-registry/trainer:latest",
                "args": [
                    "--lr=${trialParameters.lr}",
                    "--batch-size=${trialParameters.batch_size}",
                ],
            },
        },
    },
    confirmed=False,
)
```

### 3. Monitor

```
get_hpo_experiment_status(name)      # lightweight poll — prefer this
get_hpo_experiment_trials(name)      # trials with params/metrics (limit applies)
get_hpo_experiment_trial_logs(name)  # logs from the best trial so far
get_hpo_experiment_events(name)      # K8s events — scheduling / image pull issues
```

`wait_for_hpo_experiment(name)` blocks the MCP connection until the experiment
reaches `Complete` or `Failed`. Prefer polling `get_hpo_experiment_status()` unless
the user explicitly wants to wait.

### 4. Results

```
get_best_trial(name, namespace=namespace)  # optimal hyperparameters + metrics
get_successful_trials(name, namespace=namespace)  # successful trials, oldest first
rank_trials(name, namespace=namespace, top_k=5)
compare_trials(name, trial_names=["trial-a", "trial-b"], namespace=namespace)
```

When calling `rank_trials` or `compare_trials`, reuse the returned `data.namespace`
in follow-up calls, including `get_best_trial`. Both tools check that the trials
belong to the experiment UID they read. If ownership cannot be verified, check
for a recreated experiment or orphaned trials before retrying.

`rank_trials` scores every successful trial before returning the first `top_k` results
(default 5, maximum 500). It uses the experiment's objective and metric strategy
(`min`, `max` or `latest`). Ties keep creation order, then trial name. `total` counts
eligible trials. Check `excluded` for unsuccessful trials and missing or invalid scores.

To rank by a configured additional metric, supply its sorting direction explicitly,
for example `rank_trials(name, namespace=namespace, metric="loss", direction="minimize")`.
Sorting does not change how Katib aggregates observations for the metric.

`compare_trials` takes 2 to 20 distinct names from one experiment and preserves
their order. It shows parameters, metrics, and which parameters vary. The
`gap_to_best` is the absolute difference from the best objective score **among
the selected trials**. All tied winners appear in `best_trials`. Trials that
haven't succeeded or lack a usable score have a null score and gap.

## `trial_template` — the part that usually goes wrong

`trial_template` is the Katib **trialSpec**: the workload Katib clones once per
trial. It is *not* a Katib-specific wrapper — it is a complete resource
manifest with `apiVersion`, `kind` and `spec`.

Every tuned parameter must be referenced with `${trialParameters.<name>}`, and
the name must match a key in `search_space`. Katib rejects an experiment with a
searched parameter the template never references, so `create_hpo_experiment`
refuses it before the preview: add the reference, or remove the key.

The template can describe a **TrainJob**, a plain `batch/v1` Job, or a Kubeflow
training job (`TFJob`, `PyTorchJob`, `XGBoostJob`, `MPIJob`): the kinds Katib
knows how to tell finished from failed. `create_hpo_experiment` derives
`primaryContainerName` from it (see [Metrics collection](#metrics-collection)).
Any other kind, a bare Pod say, needs `successCondition` and `failureCondition`
on the trial template, so use `create_hpo_experiment_from_spec()`.

Use `list_runtimes()` (trainer client) to find a valid `runtimeRef`.

## Algorithm selection

All algorithms below except Hyperband are available directly from
`create_hpo_experiment` via the `algorithm=` parameter.

| Algorithm | `algorithm=` | Best for | Notes |
|---|---|---|---|
| Random search | `"random"` | Default. Wide spaces, easy parallelism | Strong baseline; scales with `parallel_trial_count` |
| Grid search | `"grid"` | Small discrete/categorical spaces | Trial count grows multiplicatively — keep the space tiny |
| Bayesian optimization | `"bayesianoptimization"` | Expensive trials, few parameters | Sequential; low `parallel_trial_count` works best |
| TPE | `"tpe"` | Mixed continuous + categorical | Good general-purpose sequential choice |
| Multivariate TPE | `"multivariate-tpe"` | Correlated parameters | Models parameter interactions |
| CMA-ES | `"cmaes"` | Continuous parameters, few dimensions | Continuous only — no categoricals |
| Sobol | `"sobol"` | Even coverage of a continuous space | Quasi-random; deterministic sequence |
| Hyperband | `create_hpo_experiment_from_spec()` only | Long trials where early stopping pays | Needs the `resource_name` and `r_l` algorithm settings, which the flat tool cannot pass |

Rules of thumb: start with `random` to establish a baseline; move to `tpe` or
`bayesianoptimization` when each trial is expensive; use `grid` only when the
full cross-product is small enough to enumerate.

## Search space

| Type | Form | Produces |
|---|---|---|
| Continuous, uniform | `{"min": 0.5, "max": 0.99}` | `double`, uniform distribution |
| Continuous, log-scale | `{"min": 1e-5, "max": 1e-1, "type": "loguniform"}` | `double`, logUniform |
| Discrete range | `{"min": 2, "max": 8, "type": "int"}` | `int`, uniform distribution |
| Categorical | `{"choices": [16, 32, 64]}` | `categorical` (values are stringified) |

`uniform` is the default when `type` is omitted. Use `loguniform` for anything
spanning orders of magnitude — learning rates and weight decay especially;
a uniform range from 1e-5 to 1e-1 spends 90% of its samples above 0.01.

Use `int` for whole numbers with a meaningful order (layer counts, batch sizes,
epochs). `min`, `max` and the optional `step` must all be integers. Reaching for
`choices` instead throws the ordering away: categorical values are unordered, so
the algorithm cannot learn that 4 sits between 2 and 8. Keep `choices` for
genuinely unordered options such as optimizer names or activation functions.

## Metrics collection

`primary_container_name` names the container Katib collects metrics from, and it
is derived from `trial_template`: a container every pod spec in it has, in the
order of the first (for a Kubeflow training job, the Master, Chief or Launcher
replica), or `node` when the template has none (a `TrainJob`). Set it explicitly
only when the metric-producing container is not the one that gets picked, such as
a pod whose first container is a sidecar. Katib looks the name up in every trial
pod, workers included, and rejects a pod without it, so no trial starts; both
create tools reject such a template before the preview. Name the container the
same in every replica.

## Budget and response limits

- `max_trial_count` is required, capped at **1000**; so is `spec.maxTrialCount` in a
  `create_hpo_experiment_from_spec` manifest, since Katib runs without limit when it is unset
- `parallel_trial_count` capped at **100**
- `max_failed_trials` optional — the experiment fails once it is exceeded
- Collection tools accept `limit` (default **50**, max **500**). `total` always
  reports the true count, so compare the two to detect truncation. There is no
  offset or page token: beyond 500, narrow the result instead, for example
  `get_hpo_experiment_trials(name, status="Complete")` or `get_best_trial()`.

Trial pods are retained (`retain=true`) so logs remain readable after a trial
finishes. A large experiment therefore leaves one pod per trial behind — keep
`max_trial_count` proportionate and clean up with `delete_hpo_experiment()`.

## Beyond `create_hpo_experiment`

Use `create_hpo_experiment_from_spec()` for anything the flat parameters do not
model — **early stopping** (e.g. `medianstop`), custom metrics collectors,
resume policies, or NAS. It takes a complete `V1beta1Experiment` manifest,
validates it against the Katib schema, and applies the same preview/confirm
flow. It is restricted to the `ml-engineer` persona and above.

## Cross-client: optimize, then train

```
best = get_best_trial("lr-search")
# best["data"]["parameters"] -> {"lr": "0.0123", "batch_size": "32"}
# feed those into fine_tune() or run_custom_training()
```

Parameter values arrive as **strings** (Katib stores them that way); cast them
before use in a typed training API.
