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

"""Keep retained TrainJobs readable after their runtime is deleted."""

from copy import copy
from dataclasses import dataclass

from kubeflow.trainer import TrainerClient
from kubeflow.trainer.backends.kubernetes.backend import KubernetesBackend
from kubeflow.trainer.constants import constants
from kubeflow.trainer.types.types import Runtime, TrainJob

from kubeflow_mcp.common.types import is_k8s_not_found
from kubeflow_mcp.common.utils import K8S_TIMEOUT


@dataclass(frozen=True)
class _UnknownTrainer:
    # The SDK indexes command[0] and falls back to num_nodes when the job
    # does not specify a count. Never invent a default node count.
    command: tuple[str, ...] = ("",)
    num_nodes: None = None


@dataclass(frozen=True)
class RuntimeReference:
    """Only the name survives in spec.runtimeRef. No runtime defaults are known."""

    name: str
    trainer: _UnknownTrainer = _UnknownTrainer()

    @property
    def has_launcher(self) -> bool:
        """Whether retained pods confirm the SDK's MPI node numbering."""
        return self.trainer.command[0] == "mpirun"


def for_job_reads(client: TrainerClient, *, job_name: str | None = None) -> TrainerClient:
    """Tolerate a missing runtime only during SDK job hydration.

    SDK 0.5 resolves every runtime before it reads job conditions and pods.
    Intercept just that lookup so a missing job still raises and the SDK can
    continue to handle step selection, logs, events and wait callbacks.
    """
    backend = getattr(client, "backend", None)
    if not isinstance(backend, KubernetesBackend):
        return client

    def resolve_runtime(name: str) -> Runtime | RuntimeReference:
        try:
            return backend.get_runtime(name)
        except RuntimeError as exc:
            if not is_k8s_not_found(exc):
                raise
        # SDK 0.5 reserves node-0 for an MPI launcher only when command[0]
        # is mpirun. Recover that convention from the retained pod labels.
        # Job lists expose no steps, so they need no extra Kubernetes calls.
        if job_name is not None:
            launchers = backend.core_api.list_namespaced_pod(
                namespace=backend.namespace,
                label_selector=(
                    f"{constants.JOBSET_NAME_LABEL}={job_name},"
                    f"{constants.JOBSET_RJOB_NAME_LABEL}={constants.LAUNCHER}"
                ),
                limit=1,
                _request_timeout=K8S_TIMEOUT,
            )
            if launchers.items:
                return RuntimeReference(name, _UnknownTrainer(command=("mpirun",)))
        return RuntimeReference(name)

    # Namespace clients are cached and shared with submission and runtime
    # discovery. Only these per-call copies may use the relaxed lookup.
    reader = copy(client)
    reader.backend = copy(backend)
    reader.backend.get_runtime = resolve_runtime
    return reader


def for_log_reads(client: TrainerClient, name: str) -> tuple[TrainerClient, TrainJob | None]:
    """Share one Kubernetes step mapping between active and previous log reads."""
    reader = for_job_reads(client, job_name=name)
    if reader is client:
        return reader, None

    # The SDK's tail iterator calls backend.get_job internally and yields only
    # lines. Pin that lookup on the per-call copy so cleanup cannot change the
    # selected pod between the active read and the previous-container fallback.
    get_job = reader.backend.get_job
    job = get_job(name=name)

    def pinned_job(name: str) -> TrainJob:
        return job if name == job.name else get_job(name=name)

    reader.backend.get_job = pinned_job
    return reader, job
