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

import json
import os
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from kubernetes.client import CustomObjectsApi
from kubernetes.config import ConfigException, kube_config

from kubeflow_mcp.common.utils import (
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    OWNERSHIP_MANAGED,
    OWNERSHIP_MISSING,
    OWNERSHIP_UNMANAGED,
    PIPELINES_NAMESPACE_ENV,
    PIPELINES_TOKEN_ENV,
    PIPELINES_URL_ENV,
    _get_api_client,
    get_core_v1_api,
    get_custom_objects_api,
    get_default_kubeconfig_namespace,
    get_optimizer_effective_namespace,
    get_pipelines_client,
    get_pipelines_effective_namespace,
    get_spark_client_for_namespace,
    get_spark_session_ownership,
    get_trainer_client_for_namespace,
    get_trainer_effective_namespace,
    get_trainer_ownership,
    get_training_job_status,
    reset_clients,
)
from kubeflow_mcp.spark.api.sessions import delete_spark_session
from kubeflow_mcp.trainer.api.lifecycle import delete_training_job

PATCH_CUSTOM_API = "kubeflow_mcp.common.utils.get_custom_objects_api"
PATCH_GET_API_CLIENT = "kubeflow_mcp.common.utils._get_api_client"
PATCH_TRAINER_CLIENT = "kubeflow_mcp.common.utils.get_trainer_client"


@pytest.mark.parametrize(
    "suspended,conditions,expected",
    [
        (False, [{"type": "Suspended", "status": "False"}], "Running"),
        (True, [{"type": "Suspended", "status": "True"}], "Created"),
        (False, [{"type": "Suspended", "status": "True"}], "Created"),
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
        ("Created", []),
        ("Created", ["Pending"]),
        ("Created", ["Running"]),
    ],
)
@patch(PATCH_CUSTOM_API)
def test_status_reconciliation_leaves_terminal_or_incomplete_workers_alone(
    mock_api_fn, status, workers
):
    job = SimpleNamespace(
        name="job",
        status=status,
        num_nodes=2,
        steps=[SimpleNamespace(name=f"node-{i}", status=s) for i, s in enumerate(workers)],
    )
    assert get_training_job_status(job, "workloads") == status
    mock_api_fn.assert_not_called()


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
    def test_reset_clears_cached_clients(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("KUBECONFIG", "/nonexistent/kubeconfig")
        reset_clients()
        clients = [MagicMock(name="client-1"), MagicMock(name="client-2")]
        with (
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


def _write_kubeconfig(path: Path, current: str) -> None:
    """Write a kubeconfig with ``dev`` and ``prod`` contexts, each its own cluster."""
    names = ("dev", "prod")
    config = {
        "apiVersion": "v1",
        "kind": "Config",
        "current-context": current,
        "clusters": [{"name": n, "cluster": {"server": f"https://{n}.example"}} for n in names],
        "users": [{"name": "me", "user": {"token": "t"}}],
        "contexts": [
            {"name": n, "context": {"cluster": n, "user": "me", "namespace": f"{n}-ns"}}
            for n in names
        ],
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def _host(custom_api: Any) -> str:
    return custom_api.api_client.configuration.host


class TestOneClusterPerServer:
    """Every client talks to the context chosen first, whatever current-context says later."""

    @pytest.fixture(autouse=True)
    def _fresh_clients(self) -> Iterator[None]:
        reset_clients()
        with patch("kubeflow.trainer.backends.kubernetes.backend.KubernetesBackend.verify_backend"):
            yield
        reset_clients()

    @pytest.fixture
    def kubeconfig(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        path = tmp_path / "config"
        _write_kubeconfig(path, "dev")
        monkeypatch.setenv("KUBECONFIG", str(path))
        # The Spark SDK defaults to this constant.
        monkeypatch.setattr(kube_config, "KUBE_CONFIG_DEFAULT_LOCATION", str(path))
        monkeypatch.setattr(
            "kubeflow_mcp.common.utils._SA_NAMESPACE_PATH", str(tmp_path / "not-in-a-pod")
        )
        return path

    def test_switching_context_does_not_move_later_clients(self, kubeconfig: Path) -> None:
        assert _host(get_custom_objects_api()) == "https://dev.example"

        _write_kubeconfig(kubeconfig, "prod")

        default_client = get_trainer_client_for_namespace(None)
        scoped_client = get_trainer_client_for_namespace("team-a")
        assert _host(default_client.backend.custom_api) == "https://dev.example"
        assert _host(scoped_client.backend.custom_api) == "https://dev.example"
        assert scoped_client.backend.namespace == "team-a"

    def test_replacing_the_kubeconfig_under_the_same_context_name(self, kubeconfig: Path) -> None:
        """k3s, for one, names every context ``default``."""
        get_custom_objects_api()

        text = kubeconfig.read_text(encoding="utf-8")
        kubeconfig.write_text(text.replace("dev.example", "other.example"), encoding="utf-8")

        client = get_trainer_client_for_namespace("team-a")
        assert _host(client.backend.custom_api) == "https://dev.example"
        assert _host(client.backend.core_api) == "https://dev.example"

    def test_delete_checks_ownership_and_deletes_on_one_cluster(self, kubeconfig: Path) -> None:
        """The ownership check and the delete go through different clients."""
        calls: list[tuple[str, str]] = []

        def get(api: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(("get", _host(api)))
            return {"metadata": {"labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}}}

        def delete(api: Any, *args: Any, **kwargs: Any) -> None:
            calls.append(("delete", _host(api)))

        get_custom_objects_api()
        _write_kubeconfig(kubeconfig, "prod")
        with (
            patch.object(CustomObjectsApi, "get_namespaced_custom_object", get),
            patch.object(CustomObjectsApi, "delete_namespaced_custom_object", delete),
        ):
            result = delete_training_job("nightly", namespace="team-a", confirmed=True)

        assert result["success"] is True
        assert calls == [("get", "https://dev.example"), ("delete", "https://dev.example")]

    def test_default_namespace_stays_with_the_cluster(self, kubeconfig: Path) -> None:
        assert get_default_kubeconfig_namespace() == "dev-ns"

        _write_kubeconfig(kubeconfig, "prod")

        assert get_default_kubeconfig_namespace() == "dev-ns"
        assert get_trainer_effective_namespace(None) == "dev-ns"

    def test_namespace_lookup_also_keeps_the_cluster(self, kubeconfig: Path) -> None:
        """The first call may only need the namespace, and connect to nothing."""
        assert get_default_kubeconfig_namespace() == "dev-ns"

        text = kubeconfig.read_text(encoding="utf-8")
        text = text.replace("dev.example", "other.example").replace("dev-ns", "other-ns")
        kubeconfig.write_text(text, encoding="utf-8")

        client = get_trainer_client_for_namespace(None)
        assert client.backend.namespace == "dev-ns"
        assert _host(client.backend.custom_api) == "https://dev.example"
        assert _host(get_custom_objects_api()) == "https://dev.example"

    def test_kubeconfig_replaced_while_it_is_being_read(
        self, kubeconfig: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The namespace and the connection settings come from a single read."""
        text = kubeconfig.read_text(encoding="utf-8")
        text = text.replace("dev.example", "other.example").replace("dev-ns", "other-ns")
        safe_load = yaml.safe_load

        def load_then_replace(stream: Any) -> Any:
            loaded = safe_load(stream)
            kubeconfig.write_text(text, encoding="utf-8")
            return loaded

        monkeypatch.setattr(kube_config.yaml, "safe_load", load_then_replace)

        assert get_default_kubeconfig_namespace() == "dev-ns"
        assert _host(get_custom_objects_api()) == "https://dev.example"

    def test_broken_credentials_only_matter_when_connecting(self, kubeconfig: Path) -> None:
        """Pipelines with its own URL needs the namespace, but not the Kubernetes login."""
        good = kubeconfig.read_text(encoding="utf-8")
        broken = yaml.safe_load(good)
        broken["users"][0]["user"] = {"client-certificate": "gone.crt", "client-key": "gone.key"}
        kubeconfig.write_text(yaml.safe_dump(broken), encoding="utf-8")

        assert get_default_kubeconfig_namespace() == "dev-ns"
        with pytest.raises(ConfigException, match="gone.crt"):
            get_custom_objects_api()

        # Nothing is connected yet, so the repaired file is used without a restart.
        kubeconfig.write_text(good, encoding="utf-8")
        assert _host(get_custom_objects_api()) == "https://dev.example"

    def test_overlapping_first_calls_load_once(
        self, kubeconfig: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second load could fail and forget the context that the first one connected to."""
        load_and_set = kube_config.KubeConfigLoader.load_and_set
        loads: list[str] = []
        second_load = threading.Event()

        def overlapping_load(self: Any, configuration: Any) -> None:
            loads.append(threading.current_thread().name)
            if len(loads) > 1:
                second_load.set()
                raise ConfigException("login failed")
            second_load.wait(timeout=0.5)
            load_and_set(self, configuration)

        monkeypatch.setattr(kube_config.KubeConfigLoader, "load_and_set", overlapping_load)
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(get_custom_objects_api) for _ in range(2)]
            hosts = [_host(call.result()) for call in calls]

        assert hosts == ["https://dev.example"] * 2
        assert len(loads) == 1
        _write_kubeconfig(kubeconfig, "prod")
        assert get_default_kubeconfig_namespace() == "dev-ns"

    @pytest.mark.parametrize("replaced", ["", "by another", "by an empty file"])
    def test_refreshed_token_is_saved_unless_the_kubeconfig_was_replaced(
        self, kubeconfig: Path, tmp_path: Path, replaced: str
    ) -> None:
        """The Kubernetes client saves a new token by writing back the whole file it read."""
        helper = tmp_path / "helper.py"
        token = {"access_token": "new-token", "token_expiry": "2099-01-01T00:00:00Z"}
        helper.write_text(f"print({json.dumps(json.dumps({'credential': token}))})")
        config = yaml.safe_load(kubeconfig.read_text(encoding="utf-8"))
        provider = {"cmd-path": sys.executable, "cmd-args": str(helper)}
        config["users"][0]["user"] = {"auth-provider": {"name": "gcp", "config": provider}}
        kubeconfig.write_text(yaml.safe_dump(config), encoding="utf-8")

        get_default_kubeconfig_namespace()
        if replaced == "by another":
            _write_kubeconfig(kubeconfig, "prod")
        elif replaced:
            kubeconfig.write_text("", encoding="utf-8")
        before = kubeconfig.read_text(encoding="utf-8")
        configuration = get_custom_objects_api().api_client.configuration

        assert configuration.api_key["authorization"] == "Bearer new-token"
        after = kubeconfig.read_text(encoding="utf-8")
        assert (after == before) is bool(replaced)
        assert ("new-token" in after) is not bool(replaced)

    def test_spark_client_follows_the_same_context(self, kubeconfig: Path) -> None:
        pytest.importorskip("kubeflow.spark")
        get_custom_objects_api()
        _write_kubeconfig(kubeconfig, "prod")

        client = get_spark_client_for_namespace("team-a")

        assert _host(client.backend.custom_api) == "https://dev.example"

    def test_spark_delete_stays_on_one_cluster_if_the_kubeconfig_is_replaced(
        self, kubeconfig: Path
    ) -> None:
        """The Spark SDK reads the file again, so the context name alone isn't enough."""
        pytest.importorskip("kubeflow.spark")
        calls: list[tuple[str, str]] = []

        def get(api: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(("get", _host(api)))
            return {"metadata": {"labels": {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}}}

        def delete(api: Any, *args: Any, **kwargs: Any) -> MagicMock:
            calls.append(("delete", _host(api)))
            return MagicMock()

        get_custom_objects_api()
        text = kubeconfig.read_text(encoding="utf-8")
        kubeconfig.write_text(text.replace("dev.example", "other.example"), encoding="utf-8")
        with (
            patch.object(CustomObjectsApi, "get_namespaced_custom_object", get),
            patch.object(CustomObjectsApi, "delete_namespaced_custom_object", delete),
        ):
            result = delete_spark_session("nightly", namespace="team-a", confirmed=True)

        assert result["success"] is True
        assert calls == [("get", "https://dev.example"), ("delete", "https://dev.example")]
        # Fails if a new SDK version keeps an API client that the server doesn't replace.
        backend = get_spark_client_for_namespace("team-a").backend
        apis = {k: _host(v) for k, v in vars(backend).items() if hasattr(v, "api_client")}
        assert apis == {"custom_api": "https://dev.example", "core_api": "https://dev.example"}

    def test_pipelines_endpoint_and_namespace_stay_with_the_cluster(
        self, kubeconfig: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The KFP SDK would look the endpoint up from current-context."""
        pytest.importorskip("kfp")
        from kfp.kubeflow_client.backends.kubernetes import KubernetesBackend
        from kfp.kubeflow_client.backends.kubernetes.utils import discover_host

        for var in (
            PIPELINES_URL_ENV,
            PIPELINES_TOKEN_ENV,
            PIPELINES_NAMESPACE_ENV,
            "KF_PIPELINES_ENDPOINT",
        ):
            monkeypatch.delenv(var, raising=False)
        dev_endpoint = discover_host("kubeflow").rstrip("/")
        assert dev_endpoint.startswith("https://dev.example/")
        get_custom_objects_api()

        _write_kubeconfig(kubeconfig, "prod")
        with patch.object(KubernetesBackend, "verify_backend"):
            client = get_pipelines_client(get_pipelines_effective_namespace(None))

        assert client._backend.api_config.host == dev_endpoint
        assert client._backend.namespace == "dev-ns"

    def test_kubeconfig_inside_a_pod_is_used_by_the_sdk_too(self, kubeconfig: Path) -> None:
        """The SDK prefers the ServiceAccount in a pod, _get_api_client() the kubeconfig."""
        with patch("kubeflow.common.utils.is_running_in_k8s", return_value=True):
            client = get_trainer_client_for_namespace(None)

        assert _host(client.backend.custom_api) == _host(get_custom_objects_api())
        assert client.backend.namespace == "dev-ns"

    def test_reset_clients_picks_up_the_new_context(self, kubeconfig: Path) -> None:
        get_custom_objects_api()
        _write_kubeconfig(kubeconfig, "prod")

        reset_clients()

        assert _host(get_custom_objects_api()) == "https://prod.example"
        assert get_default_kubeconfig_namespace() == "prod-ns"

    def test_kubeconfig_created_after_a_failed_call_is_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "later"
        monkeypatch.setenv("KUBECONFIG", str(path))
        monkeypatch.setattr(
            "kubeflow_mcp.common.utils._SA_NAMESPACE_PATH", str(tmp_path / "missing")
        )
        with pytest.raises(RuntimeError, match="no kubeconfig found"):
            get_default_kubeconfig_namespace()

        _write_kubeconfig(path, "dev")

        assert get_default_kubeconfig_namespace() == "dev-ns"


class TestGetApiClientConfigLoading:
    @pytest.fixture(autouse=True)
    def _fresh_client(self) -> Iterator[None]:
        reset_clients()
        with patch("kubernetes.config.load_incluster_config") as incluster:
            yield
        incluster.assert_not_called()
        reset_clients()

    def test_single_kubeconfig_path(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _write_kubeconfig(tmp_path / "config", "dev")
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "config"))
        assert _get_api_client().configuration.host == "https://dev.example"

    def test_kubeconfig_path_list(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A KUBECONFIG list loads when any entry exists; the client merges the list."""
        _write_kubeconfig(tmp_path / "b.yaml", "dev")
        paths = [str(tmp_path / "missing.yaml"), str(tmp_path / "b.yaml")]
        monkeypatch.setenv("KUBECONFIG", os.pathsep.join(paths))
        assert _get_api_client().configuration.host == "https://dev.example"

    def test_empty_kubeconfig_uses_default_location(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("KUBECONFIG", "")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))  # expanduser on Windows
        (tmp_path / ".kube").mkdir()
        _write_kubeconfig(tmp_path / ".kube" / "config", "dev")
        assert _get_api_client().configuration.host == "https://dev.example"

    def test_kubeconfig_read_at_call_time(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """KUBECONFIG set after import is honoured (KUBE_CONFIG_DEFAULT_LOCATION is not)."""
        _write_kubeconfig(tmp_path / "late.yaml", "dev")
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "late.yaml"))
        monkeypatch.setattr(kube_config, "KUBE_CONFIG_DEFAULT_LOCATION", "/nonexistent/kubeconfig")
        assert _get_api_client().configuration.host == "https://dev.example"

    def test_relative_certificate_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A relative path is relative to its kubeconfig, not to the working directory."""
        _write_kubeconfig(tmp_path / "config", "dev")
        config = yaml.safe_load((tmp_path / "config").read_text(encoding="utf-8"))
        config["clusters"][0]["cluster"]["certificate-authority"] = "ca.crt"
        (tmp_path / "config").write_text(yaml.safe_dump(config), encoding="utf-8")
        (tmp_path / "ca.crt").touch()
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "config"))
        assert _get_api_client().configuration.ssl_ca_cert == str(tmp_path / "ca.crt")


class TestGetApiClientInCluster:
    def test_in_cluster_fallback_does_not_write_to_stdout(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The fallback notice must stay off stdout, which is the stdio transport's wire."""
        monkeypatch.setenv("KUBECONFIG", "/nonexistent/kubeconfig")
        reset_clients()
        with (
            patch("kubernetes.config.load_incluster_config") as mock_incluster,
            patch("kubernetes.client"),
        ):
            _get_api_client()

        mock_incluster.assert_called_once()
        assert capsys.readouterr().out == ""
        reset_clients()


class TestGetDefaultKubeconfigNamespace:
    def test_corrupt_kubeconfig_fails_when_not_running_in_cluster(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        kubeconfig = tmp_path / "corrupt-config"
        kubeconfig.touch()
        monkeypatch.setenv("KUBECONFIG", str(kubeconfig))
        monkeypatch.setattr(
            "kubeflow_mcp.common.utils._SA_NAMESPACE_PATH",
            str(tmp_path / "missing-service-account-namespace"),
        )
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
    @pytest.fixture(autouse=True)
    def _kubeconfig(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
        _write_kubeconfig(tmp_path / "config", "dev")
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "config"))
        reset_clients()
        yield
        reset_clients()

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
    def fake_sdk(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ModuleType]:
        """A stand-in ``kubeflow.pipelines`` so the factory runs without kfp."""
        sdk = ModuleType("kubeflow.pipelines")
        sdk.KubernetesBackendConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        sdk.PipelinesClient = MagicMock(side_effect=lambda backend_config: backend_config)
        monkeypatch.setitem(sys.modules, "kubeflow.pipelines", sdk)
        for var in (PIPELINES_URL_ENV, PIPELINES_TOKEN_ENV, PIPELINES_NAMESPACE_ENV):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv("KF_PIPELINES_ENDPOINT", raising=False)
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "missing"))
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

    @pytest.mark.parametrize("found_first", ["KF_PIPELINES_ENDPOINT", "in-cluster service"])
    def test_sdk_lookup_is_kept_when_it_does_not_reach_the_kubeconfig(
        self, fake_sdk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, found_first: str
    ) -> None:
        kubeconfig = tmp_path / "config"
        _write_kubeconfig(kubeconfig, "dev")
        monkeypatch.setenv("KUBECONFIG", str(kubeconfig))
        if found_first == "KF_PIPELINES_ENDPOINT":
            monkeypatch.setenv(found_first, "https://kfp.example.com")
        else:
            sa_namespace = tmp_path / "namespace"
            sa_namespace.write_text("pod-ns", encoding="utf-8")
            monkeypatch.setattr("kubeflow_mcp.common.utils._SA_NAMESPACE_PATH", str(sa_namespace))

        assert get_pipelines_client("team-a").base_url is None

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
