---
name: kubeflow-training
description: >-
  Train and fine-tune AI models on Kubernetes with Kubeflow Trainer. Use when
  the user wants to run distributed training (PyTorch DDP/FSDP, DeepSpeed),
  fine-tune a HuggingFace model (LoRA/QLoRA), size GPU resources for a model,
  or debug stuck/failed TrainJobs on any Kubernetes platform (vanilla K8s,
  Kind, Minikube, OpenShift, EKS, GKE).
license: Apache-2.0
metadata:
  homepage: https://github.com/kubeflow/mcp-server
---

# Kubeflow Training

Train and fine-tune AI models on Kubernetes through the Kubeflow MCP server
(`kubeflow-mcp`). This skill pairs with that server: the tools do the work,
and the reference guides below provide details on demand.

## Prerequisites

- Kubeflow Trainer installed on the cluster (TrainJob CRD must exist). Supported
  Trainer, SDK, Python, and Kubernetes versions are listed in the
  [compatibility matrix](https://github.com/kubeflow/mcp-server#requirements)
  of the server README.
- The `kubeflow-mcp` MCP server connected. Its default `readonly` persona
  cannot submit jobs; use `--persona data-scientist` or higher. The plugin's
  `mcp.json` starts the server with `--persona data-scientist` for hosts that
  load Agent Plugins MCP configuration.

## Workflow

Always follow the phases in order:

1. **Planning** — call `pre_flight()` first (pass `model=` for GPU sizing).
   It checks compatibility, cluster resources, and available runtimes in one
   shot.
2. **Discovery** — list runtimes and existing jobs before creating anything.
3. **Training** — preview before submitting: call training tools with
   `confirmed=False` first, inspect the plan, then call again with
   `confirmed=True`. Requires the `data-scientist` persona or higher;
   `readonly` has no `fine_tune` or `run_custom_training`.
4. **Monitoring** — watch job status; use `get_training_job()` and
   `get_training_events()` to debug stuck or failed jobs.

## Reference guides

Read these only when the task needs them — do not preload all of them:

- [Training patterns](references/training-patterns.md) — distributed training
  (DDP/FSDP/DeepSpeed) and LoRA/QLoRA code patterns for
  `run_custom_training()`.
- [Platform fixes](references/platform-fixes.md) — platform-specific issues:
  OpenShift emptyDir volumes, tolerations, HuggingFace cache directories.
- [Troubleshooting](references/troubleshooting.md) — error-to-fix tables,
  diagnostics, known limitations, and recovery actions.

When this skill is served by an MCP server, the relative links resolve to
supporting files in the same skill (`skill://kubeflow-training/references/...`).
Read them from the same server through `resources/read`.

## Safety

- Never submit a training job without a confirmed preview.
- Treat cluster mutations (create/delete jobs) as actions requiring explicit
  user intent.
