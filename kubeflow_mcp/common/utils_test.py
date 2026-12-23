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

"""Tests for common/utils.py — K8s client singletons, namespace resolution."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.common.constants import JobStatus
from kubeflow_mcp.common.utils import (
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    OWNERSHIP_MANAGED,
    OWNERSHIP_MISSING,
    OWNERSHIP_UNMANAGED,
    PIPELINES_NAMESPACE_ENV,
    PIPELINES_TOKEN_ENV,
    PIPELINES_URL_ENV,
    TRAINJOB_SUSPENDED,
    _get_api_client,
    get_core_v1_api,
    get_custom_objects_api,
    get_default_kubeconfig_namespace,
    get_optimizer_effective_namespace,
    get_pipelines_client,
    get_pipelines_effective_namespace,
    get_spark_session_ownership,
    get_trainer_client_for_namespace,
    get_trainer_effective_namespace,
    get_trainer_ownership,
    get_training_job_status,
    list_trainjob_resources,
    reset_clients,
)

PATCH_CUSTOM_API = "kubeflow_mcp.common.utils.get_custom_objects_api"
PATCH_GET_API_CLIENT = "kubeflow_mcp.common.utils._get_api_client"
PATCH_TRAINER_CLIENT = "kubeflow_mcp.common.utils.get_trainer_client"


@pytest.mark.parametrize(
    "suspended,conditions,expected",
    [
        (False, [{"type": "Suspended", "status": "False"}], "Running"),
        (True, [{"type": "Suspended", "status": "True"}], "Suspended"),
        (False, [{"type": "Suspended", "status": "True"}], "Suspended"),
        (False, [{"type": "Complete", "status": "True"}], "Complete"),
        (False, [{"type": "Failed", "status": "True"}], "Failed"),
    ],
)
@patch(PATCH_CUSTOM_API)
def test_reconcile_created_job_with_active_workers(mock_api_fn, suspended, conditions, expected):
    job = SimpleNamespace(
        name="resumed-job",
        status="Created",
        num_nodes=2,
        steps=[
            SimpleNamespace(name=f"node-{i}", status=status)
            for i, status in enumerate(["Running", "Succeeded"])
        ],
    )
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "spec": {"suspend": suspended},
        "status": {"conditions": conditions},
    }
    assert get_training_job_status(job, "workloads") == expected
    assert (
        mock_api_fn.return_value.get_namespaced_custom_object.call_args.kwargs["namespace"]
        == "workloads"
    )


@pytest.mark.parametrize(
    "status,workers",
    [
        ("Complete", ["Running"]),
        ("Failed", ["Running"]),
        ("Running", ["Running", "Running"]),
        ("Suspended", []),
    ],
)
@patch(PATCH_CUSTOM_API)
def test_status_reconciliation_trusts_any_sdk_status_but_created(
    mock_api_fn: MagicMock, status: str, workers: list[str]
) -> None:
    """Only ``Created`` is ambiguous in SDK 0.5; an SDK that reports ``Suspended`` passes through."""
    job = SimpleNamespace(
        name="job",
        status=status,
        num_nodes=2,
        steps=[SimpleNamespace(name=f"node-{i}", status=s) for i, s in enumerate(workers)],
    )
    assert get_training_job_status(job, "workloads") == status
    mock_api_fn.assert_not_called()


@pytest.mark.parametrize("workers", [[], ["Pending"], ["Running"], ["Pending", "Running"]])
@patch(PATCH_CUSTOM_API)
def test_created_job_without_all_workers_active_stays_created(
    mock_api_fn: MagicMock, workers: list[str]
) -> None:
    job = SimpleNamespace(
        name="job",
        status="Created",
        num_nodes=2,
        steps=[SimpleNamespace(name=f"node-{i}", status=s) for i, s in enumerate(workers)],
    )
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "spec": {"suspend": False},
        "status": {},
    }
    assert get_training_job_status(job, "workloads") == "Created"


@pytest.mark.parametrize(
    "spec,conditions",
    [
        # Suspended through update_training_job: the controller has set the condition.
        ({"suspend": True}, [{"type": "Suspended", "status": "True", "reason": "Suspended"}]),
        # Created suspended (e.g. queued by Kueue) before the controller's first reconcile.
        ({"suspend": True}, []),
        # Kueue admitted the job but the controller has not resumed it yet.
        ({"suspend": False}, [{"type": "Suspended", "status": "True", "reason": "Suspended"}]),
    ],
)
@pytest.mark.parametrize("workers", [[], ["Pending", "Pending"]])
@patch(PATCH_CUSTOM_API)
def test_suspended_job_reports_suspended(
    mock_api_fn: MagicMock,
    spec: dict[str, Any],
    conditions: list[dict[str, str]],
    workers: list[str],
) -> None:
    """Regression for #836: SDK 0.5 reports a suspended job as ``Created``.

    Its workers are gone or never started, so it was never checked against the TrainJob.
    """
    job = SimpleNamespace(
        name="paused-job",
        status="Created",
        num_nodes=2,
        steps=[SimpleNamespace(name=f"node-{i}", status=s) for i, s in enumerate(workers)],
    )
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "spec": spec,
        "status": {"conditions": conditions},
    }
    assert get_training_job_status(job, "workloads") == "Suspended"
    assert (
        mock_api_fn.return_value.get_namespaced_custom_object.call_args.kwargs["name"]
        == "paused-job"
    )


@pytest.mark.parametrize("terminal", ["Complete", "Failed"])
@patch(PATCH_CUSTOM_API)
def test_a_finished_job_keeps_its_terminal_status_when_suspended(
    mock_api_fn: MagicMock, terminal: str
) -> None:
    """Trainer accepts spec.suspend on a finished job; it stays finished."""
    job = SimpleNamespace(name="done-job", status="Created", num_nodes=1, steps=[])
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "spec": {"suspend": True},
        "status": {
            "conditions": [
                {"type": "Suspended", "status": "True"},
                {"type": terminal, "status": "True"},
            ]
        },
    }
    assert get_training_job_status(job, "workloads") == terminal


@pytest.mark.parametrize(
    ("trainjobs", "expected"),
    [
        ({"paused-job": {"spec": {"suspend": True}}}, "Suspended"),
        ({"paused-job": {"spec": {}}}, "Created"),
        # Deleted between the SDK's list and ours: nothing to reconcile with.
        ({}, "Created"),
    ],
)
@patch(PATCH_CUSTOM_API)
def test_status_uses_trainjobs_already_read(
    mock_api_fn: MagicMock, trainjobs: dict[str, dict[str, Any]], expected: str
) -> None:
    job = SimpleNamespace(name="paused-job", status="Created", num_nodes=1, steps=[])
    assert get_training_job_status(job, "workloads", trainjobs) == expected
    mock_api_fn.assert_not_called()


@patch(PATCH_CUSTOM_API)
def test_list_trainjob_resources_keys_by_name(mock_api_fn: MagicMock) -> None:
    items = [{"metadata": {"name": "a"}}, {"metadata": {"name": "b"}}, {"metadata": {}}]
    mock_api_fn.return_value.list_namespaced_custom_object.return_value = {"items": items}

    assert list_trainjob_resources("workloads") == {"a": items[0], "b": items[1]}
    kwargs = mock_api_fn.return_value.list_namespaced_custom_object.call_args.kwargs
    assert kwargs["namespace"] == "workloads"
    assert kwargs["plural"] == "trainjobs"


@patch(PATCH_CUSTOM_API)
def test_list_trainjob_resources_returns_none_when_the_read_fails(
    mock_api_fn: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """None, not {}: callers then read each job by name instead of leaving all of them
    unreconciled."""
    mock_api_fn.return_value.list_namespaced_custom_object.side_effect = TimeoutError("timed out")
    with caplog.at_level("WARNING", logger="kubeflow_mcp.common.utils"):
        assert list_trainjob_resources("workloads") is None
    assert "Could not list TrainJobs in namespace workloads" in caplog.text


_CREATED_AT = datetime(2026, 12, 23, 18, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("cr_created", "expected"),
    [
        # The TrainJob read is the one the SDK reported.
        ("2026-12-23T18:00:00Z", "Complete"),
        # Deleted and recreated under the same name in between: keep the SDK's status
        # rather than mix the two jobs.
        ("2026-12-23T18:05:00Z", "Created"),
        # No creation time to compare: reconcile as before.
        (None, "Complete"),
    ],
)
@patch(PATCH_CUSTOM_API)
def test_status_is_not_taken_from_a_job_that_reused_the_name(
    mock_api_fn: MagicMock, cr_created: str | None, expected: str
) -> None:
    job = SimpleNamespace(
        name="job", status="Created", num_nodes=1, steps=[], creation_timestamp=_CREATED_AT
    )
    metadata = (
        {"name": "job"} if cr_created is None else {"name": "job", "creationTimestamp": cr_created}
    )
    mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
        "metadata": metadata,
        "spec": {"suspend": True},
        "status": {"conditions": [{"type": "Complete", "status": "True"}]},
    }
    assert get_training_job_status(job, "workloads") == expected


def test_suspended_status_matches_the_sdk_constant() -> None:
    from kubeflow.trainer.constants import constants as trainer_constants

    assert TRAINJOB_SUSPENDED == getattr(trainer_constants, "TRAINJOB_SUSPENDED", "Suspended")
    assert TRAINJOB_SUSPENDED == JobStatus.SUSPENDED


@patch(PATCH_CUSTOM_API)
def test_status_reconciliation_preserves_sdk_status_if_api_fails(mock_api_fn):
    mock_api_fn.return_value.get_namespaced_custom_object.side_effect = RuntimeError("Forbidden")
    job = SimpleNamespace(
        name="job",
        status="Created",
        num_nodes=1,
        steps=[SimpleNamespace(name="node-0", status="Running")],
    )
    assert get_training_job_status(job, "workloads") == "Created"


class TestGetTrainerOwnership:
    @patch(PATCH_CUSTOM_API)
    def test_managed_when_label_present(self, mock_api_fn):
        mock_api = MagicMock()
        mock_api.get_namespaced_custom_object.return_value = {
            "metadata": {"labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}}
        }
        mock_api_fn.return_value = mock_api
        assert get_trainer_ownership("my-job", "default") == OWNERSHIP_MANAGED

    @patch(PATCH_CUSTOM_API)
    def test_unmanaged_when_label_missing(self, mock_api_fn):
        mock_api = MagicMock()
        mock_api.get_namespaced_custom_object.return_value = {
            "metadata": {"labels": {"other-label": "value"}}
        }
        mock_api_fn.return_value = mock_api
        assert get_trainer_ownership("my-job", "default") == OWNERSHIP_UNMANAGED

    @patch(PATCH_CUSTOM_API)
    def test_unmanaged_when_no_labels(self, mock_api_fn):
        mock_api = MagicMock()
        mock_api.get_namespaced_custom_object.return_value = {"metadata": {}}
        mock_api_fn.return_value = mock_api
        assert get_trainer_ownership("my-job", "default") == OWNERSHIP_UNMANAGED

    @patch(PATCH_CUSTOM_API)
    def test_missing_on_404_is_distinct_from_unmanaged(self, mock_api_fn):
        """A job that does not exist must not be reported as merely unlabelled:
        the two need opposite responses from the ownership gate."""
        from kubernetes.client.exceptions import ApiException

        mock_api = MagicMock()
        mock_api.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        mock_api_fn.return_value = mock_api
        assert get_trainer_ownership("missing-job", "default") == OWNERSHIP_MISSING

    @patch(PATCH_CUSTOM_API)
    def test_returns_none_on_other_api_error(self, mock_api_fn):
        mock_api = MagicMock()
        mock_api.get_namespaced_custom_object.side_effect = Exception("connection refused")
        mock_api_fn.return_value = mock_api
        assert get_trainer_ownership("my-job", "default") is None


class TestGetSparkSessionOwnership:
    @patch(PATCH_CUSTOM_API)
    def test_managed_when_label_present(self, mock_api_fn):
        mock_api_fn.return_value.get_namespaced_custom_object.return_value = {
            "metadata": {"labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}}
        }
        assert get_spark_session_ownership("etl", "default") == "managed"

    @patch(PATCH_CUSTOM_API)
    def test_not_found_on_404(self, mock_api_fn):
        from kubernetes.client.exceptions import ApiException

        mock_api_fn.return_value.get_namespaced_custom_object.side_effect = ApiException(
            status=404, reason="Not Found"
        )
        assert get_spark_session_ownership("gone", "default") == "not_found"

    @pytest.mark.parametrize("status", [401, 403])
    @patch(PATCH_CUSTOM_API)
    def test_forbidden_is_distinct_from_unknown(self, mock_api_fn, status):
        """A denied read is the caller's RBAC, not an API failure: delete needs
        to report it as PERMISSION_DENIED rather than SDK_ERROR."""
        from kubernetes.client.exceptions import ApiException

        mock_api_fn.return_value.get_namespaced_custom_object.side_effect = ApiException(
            status=status, reason="Forbidden"
        )
        assert get_spark_session_ownership("etl", "team-b") == "forbidden"

    @patch(PATCH_CUSTOM_API)
    def test_unknown_on_other_api_error(self, mock_api_fn):
        mock_api_fn.return_value.get_namespaced_custom_object.side_effect = Exception(
            "connection refused"
        )
        assert get_spark_session_ownership("etl", "default") == "unknown"


class TestResetClients:
    def test_reset_clears_cached_clients(self):
        reset_clients()
        clients = [MagicMock(name="client-1"), MagicMock(name="client-2")]
        with (
            patch("kubernetes.config.load_kube_config"),
            patch("kubernetes.config.load_incluster_config"),
            patch("kubernetes.client") as mock_client,
        ):
            mock_client.Configuration.get_default_copy.return_value = MagicMock()
            mock_client.ApiClient.side_effect = clients

            first = _get_api_client()
            assert mock_client.ApiClient.call_count == 1

            reset_clients()

            second = _get_api_client()
            assert mock_client.ApiClient.call_count == 2
            assert first is clients[0]
            assert second is clients[1]

        reset_clients()


class TestGetApiClientConfigLoading:
    def _load(self, monkeypatch, kubeconfig):
        if kubeconfig is None:
            monkeypatch.delenv("KUBECONFIG", raising=False)
        else:
            monkeypatch.setenv("KUBECONFIG", kubeconfig)
        reset_clients()
        with (
            patch("kubernetes.config.load_kube_config") as mock_kube,
            patch("kubernetes.config.load_incluster_config") as mock_incluster,
            patch("kubernetes.client"),
        ):
            _get_api_client()
        reset_clients()
        return mock_kube, mock_incluster

    def test_single_kubeconfig_path(self, monkeypatch, tmp_path):
        kubeconfig = tmp_path / "config"
        kubeconfig.touch()
        mock_kube, mock_incluster = self._load(monkeypatch, str(kubeconfig))
        mock_kube.assert_called_once_with(config_file=str(kubeconfig))
        mock_incluster.assert_not_called()

    def test_kubeconfig_path_list(self, monkeypatch, tmp_path):
        """A KUBECONFIG list loads when any entry exists; the client merges the list."""
        existing = tmp_path / "b.yaml"
        existing.touch()
        paths = os.pathsep.join([str(tmp_path / "missing.yaml"), str(existing)])
        mock_kube, mock_incluster = self._load(monkeypatch, paths)
        mock_kube.assert_called_once_with(config_file=paths)
        mock_incluster.assert_not_called()

    def test_empty_kubeconfig_uses_default_location(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))  # expanduser on Windows
        (tmp_path / ".kube").mkdir()
        (tmp_path / ".kube" / "config").touch()
        mock_kube, mock_incluster = self._load(monkeypatch, "")
        mock_kube.assert_called_once_with(config_file="~/.kube/config")
        mock_incluster.assert_not_called()

    def test_kubeconfig_read_at_call_time(self, monkeypatch, tmp_path):
        """KUBECONFIG set after import is honoured (KUBE_CONFIG_DEFAULT_LOCATION is not)."""
        kubeconfig = tmp_path / "late.yaml"
        kubeconfig.touch()
        with patch("kubernetes.config.KUBE_CONFIG_DEFAULT_LOCATION", "/nonexistent/kubeconfig"):
            mock_kube, _ = self._load(monkeypatch, str(kubeconfig))
        mock_kube.assert_called_once_with(config_file=str(kubeconfig))

    def test_in_cluster_fallback_does_not_write_to_stdout(self, monkeypatch, capsys):
        """The fallback notice must stay off stdout, which is the stdio transport's wire."""
        monkeypatch.setenv("KUBECONFIG", "/nonexistent/kubeconfig")
        reset_clients()
        with (
            patch("kubernetes.config.load_kube_config") as mock_kube,
            patch("kubernetes.config.load_incluster_config") as mock_incluster,
            patch("kubernetes.client"),
        ):
            _get_api_client()

        mock_kube.assert_not_called()
        mock_incluster.assert_called_once()
        assert capsys.readouterr().out == ""
        reset_clients()


class TestGetDefaultKubeconfigNamespace:
    def test_corrupt_kubeconfig_fails_when_not_running_in_cluster(self, monkeypatch, tmp_path):
        kubeconfig = tmp_path / "corrupt-config"
        kubeconfig.touch()
        monkeypatch.setenv("KUBECONFIG", str(kubeconfig))
        monkeypatch.setattr(
            "kubeflow_mcp.common.utils._SA_NAMESPACE_PATH",
            str(tmp_path / "missing-service-account-namespace"),
        )
        with patch(
            "kubernetes.config.list_kube_config_contexts",
            side_effect=ValueError("invalid kubeconfig"),
        ):
            with pytest.raises(RuntimeError, match="kubeconfig is invalid"):
                get_default_kubeconfig_namespace()


class TestGetCoreV1Api:
    @patch(PATCH_GET_API_CLIENT)
    def test_returns_core_v1_api_instance(self, mock_api_client):
        mock_api_client.return_value = MagicMock()
        result = get_core_v1_api()
        from kubernetes.client import CoreV1Api

        assert isinstance(result, CoreV1Api)

    @patch(PATCH_GET_API_CLIENT)
    def test_uses_shared_api_client(self, mock_api_client):
        shared_client = MagicMock()
        mock_api_client.return_value = shared_client
        get_core_v1_api()
        mock_api_client.assert_called_once()


class TestGetCustomObjectsApi:
    @patch(PATCH_GET_API_CLIENT)
    def test_returns_custom_objects_api_instance(self, mock_api_client):
        mock_api_client.return_value = MagicMock()
        result = get_custom_objects_api()
        from kubernetes.client import CustomObjectsApi

        assert isinstance(result, CustomObjectsApi)

    @patch(PATCH_GET_API_CLIENT)
    def test_uses_shared_api_client(self, mock_api_client):
        shared_client = MagicMock()
        mock_api_client.return_value = shared_client
        get_custom_objects_api()
        mock_api_client.assert_called_once()


class TestGetTrainerEffectiveNamespace:
    def test_explicit_namespace_returned(self):
        assert get_trainer_effective_namespace("my-ns") == "my-ns"

    @patch(PATCH_TRAINER_CLIENT)
    def test_reads_backend_namespace(self, mock_trainer):
        mock_trainer.return_value = SimpleNamespace(
            backend=SimpleNamespace(namespace="from-kubeconfig")
        )
        assert get_trainer_effective_namespace(None) == "from-kubeconfig"

    @patch(PATCH_TRAINER_CLIENT)
    def test_falls_back_to_default(self, mock_trainer):
        mock_trainer.return_value = SimpleNamespace(backend=SimpleNamespace())
        assert get_trainer_effective_namespace(None) == "default"


class TestGetTrainerClientForNamespace:
    @patch(PATCH_TRAINER_CLIENT)
    def test_none_returns_singleton(self, mock_trainer):
        sentinel = MagicMock(name="singleton")
        mock_trainer.return_value = sentinel
        result = get_trainer_client_for_namespace(None)
        assert result is sentinel

    @patch("kubeflow_mcp.common.utils.TrainerClient")
    def test_explicit_namespace_creates_new_client(self, mock_cls):
        from kubeflow_mcp.common.utils import _ns_client_cache, _ns_client_lock

        with _ns_client_lock:
            _ns_client_cache.pop("test-ns", None)
        mock_cls.return_value = MagicMock(name="scoped-client")
        result = get_trainer_client_for_namespace("test-ns")
        assert result is mock_cls.return_value
        mock_cls.assert_called_once()
        with _ns_client_lock:
            _ns_client_cache.pop("test-ns", None)

    @patch("kubeflow_mcp.common.utils.TrainerClient")
    def test_cached_namespace_returns_same_client(self, mock_cls):
        from kubeflow_mcp.common.utils import _ns_client_cache, _ns_client_lock

        with _ns_client_lock:
            _ns_client_cache.pop("cache-ns", None)
        mock_cls.return_value = MagicMock(name="scoped-client")
        first = get_trainer_client_for_namespace("cache-ns")
        second = get_trainer_client_for_namespace("cache-ns")
        assert first is second
        assert mock_cls.call_count == 1
        with _ns_client_lock:
            _ns_client_cache.pop("cache-ns", None)


class TestPipelinesClient:
    @pytest.fixture
    def fake_sdk(self, monkeypatch):
        """A stand-in ``kubeflow.pipelines`` so the factory runs without kfp."""
        sdk = ModuleType("kubeflow.pipelines")
        sdk.KubernetesBackendConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        sdk.PipelinesClient = MagicMock(side_effect=lambda backend_config: backend_config)
        monkeypatch.setitem(sys.modules, "kubeflow.pipelines", sdk)
        for var in (PIPELINES_URL_ENV, PIPELINES_TOKEN_ENV, PIPELINES_NAMESPACE_ENV):
            monkeypatch.delenv(var, raising=False)
        reset_clients()
        yield sdk
        reset_clients()

    def test_namespace_is_passed_explicitly(self, fake_sdk):
        config = get_pipelines_client("team-a")

        assert config.namespace == "team-a"
        assert config.base_url is None and config.user_token is None

    def test_url_and_token_come_from_the_environment(self, fake_sdk, monkeypatch):
        monkeypatch.setenv(PIPELINES_URL_ENV, "https://kfp.example.com")
        monkeypatch.setenv(PIPELINES_TOKEN_ENV, "secret")

        config = get_pipelines_client("team-a")

        assert config.base_url == "https://kfp.example.com"
        assert config.user_token == "secret"

    def test_cached_per_namespace_and_cleared_by_reset(self, fake_sdk):
        assert get_pipelines_client("a") is get_pipelines_client("a")
        assert get_pipelines_client("a") is not get_pipelines_client("b")
        assert fake_sdk.PipelinesClient.call_count == 2

        reset_clients()
        get_pipelines_client("a")

        assert fake_sdk.PipelinesClient.call_count == 3

    def test_effective_namespace_order(self, monkeypatch):
        monkeypatch.delenv(PIPELINES_NAMESPACE_ENV, raising=False)
        with patch(
            "kubeflow_mcp.common.utils.get_default_kubeconfig_namespace",
            return_value="kube-default",
        ):
            assert get_pipelines_effective_namespace("explicit") == "explicit"
            assert get_pipelines_effective_namespace(None) == "kube-default"
            monkeypatch.setenv(PIPELINES_NAMESPACE_ENV, " pipelines-ns ")
            assert get_pipelines_effective_namespace(None) == "pipelines-ns"

    def test_cache_evicts_oldest_when_full(self, fake_sdk):
        from kubeflow_mcp.common.utils import _NS_CLIENT_CACHE_MAX, _pipelines_client_cache

        reset_clients()
        for i in range(_NS_CLIENT_CACHE_MAX + 1):
            get_pipelines_client(f"ns-{i}")

        assert len(_pipelines_client_cache) == _NS_CLIENT_CACHE_MAX
        assert "ns-0" not in _pipelines_client_cache
        assert f"ns-{_NS_CLIENT_CACHE_MAX}" in _pipelines_client_cache


def test_optimizer_namespace_resolves_without_building_an_sdk_client():
    """OptimizerClient() also builds a Trainer backend whose first read has no
    timeout, so resolving a namespace must not construct it."""
    with (
        patch("kubeflow.optimizer.OptimizerClient", side_effect=AssertionError("built")),
        patch(
            "kubeflow_mcp.common.utils.get_default_kubeconfig_namespace",
            return_value="kube-default",
        ),
    ):
        assert get_optimizer_effective_namespace(None) == "kube-default"
        assert get_optimizer_effective_namespace("explicit") == "explicit"
