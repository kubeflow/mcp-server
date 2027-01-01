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

"""OpenTelemetry tracing and metrics tests."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.core import telemetry
from kubeflow_mcp.core.server import _audit_wrap


class _FakeSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, object] = {}
        self.exceptions: list[BaseException] = []
        self.status_code: object | None = None
        self.status_description: str | None = None

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def record_exception(self, exception: BaseException) -> None:
        self.exceptions.append(exception)

    def set_status(self, code: object, description: str | None = None) -> None:
        self.status_code = code
        self.status_description = description


class _FakeTracer:
    def __init__(self, span: _FakeSpan) -> None:
        self._span = span
        self.last_span_name: str | None = None
        self.last_span_kwargs: dict[str, object] = {}

    @contextmanager
    def start_as_current_span(self, name: str, **kwargs):
        self.last_span_name = name
        self.last_span_kwargs = kwargs
        yield self._span


class _FakeBreaker:
    def __init__(self, can_execute: bool = True) -> None:
        self._can_execute = can_execute
        self.successes = 0
        self.failures = 0
        self.releases = 0

    def acquire(self) -> int | None:
        return 0 if self._can_execute else None

    def record_success(self, generation: int | None = None) -> None:
        self.successes += 1

    def record_failure(self, generation: int | None = None) -> None:
        self.failures += 1

    def release(self, generation: int | None = None) -> None:
        self.releases += 1


def test_get_tracer_returns_noop_when_otel_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", False)
    tracer = telemetry.get_tracer("test")
    with tracer.start_as_current_span("span") as span:
        span.set_attribute("k", "v")
        span.record_exception(ValueError("boom"))


def test_setup_tracing_noop_when_otel_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", False)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    assert telemetry.setup_tracing("http://collector:4318/v1/traces") is False


def test_setup_tracing_logs_install_command_when_otel_unavailable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", False)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)

    with caplog.at_level(logging.WARNING, logger=telemetry.__name__):
        assert telemetry.setup_tracing("http://collector:4318/v1/traces") is False

    assert "uv sync --group otel" in caplog.text


def test_setup_tracing_configures_provider_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    class _FakeProvider:
        def __init__(self, resource: object) -> None:
            calls["resource"] = resource
            self._processors: list[object] = []

        def add_span_processor(self, processor: object) -> None:
            self._processors.append(processor)
            calls["processor"] = processor

        def shutdown(self) -> None:
            pass

    class _FakeResource:
        @staticmethod
        def create(data: dict[str, str]) -> dict[str, str]:
            return data

    class _FakeBatchProcessor:
        def __init__(self, exporter: object, **kwargs) -> None:
            self.exporter = exporter

    class _FakeExporter:
        def __init__(self, endpoint: str, **kwargs) -> None:
            self.endpoint = endpoint
            calls["endpoint"] = endpoint

    fake_trace = SimpleNamespace()

    def _set_tracer_provider(provider: object) -> None:
        calls["provider"] = provider

    def _get_tracer(name: str) -> str:
        return f"tracer:{name}"

    def _get_tracer_provider() -> object:
        return object()

    fake_trace.set_tracer_provider = _set_tracer_provider
    fake_trace.get_tracer = _get_tracer
    fake_trace.get_tracer_provider = _get_tracer_provider

    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_endpoint", None, raising=False)
    monkeypatch.setattr(telemetry, "Resource", _FakeResource, raising=False)
    monkeypatch.setattr(telemetry, "TracerProvider", _FakeProvider, raising=False)
    monkeypatch.setattr(telemetry, "BatchSpanProcessor", _FakeBatchProcessor, raising=False)
    monkeypatch.setattr(telemetry, "OTLPSpanExporter", _FakeExporter, raising=False)
    monkeypatch.setattr(telemetry, "_otel_trace", fake_trace, raising=False)

    assert telemetry.setup_tracing("http://collector:4318/v1/traces", "kubeflow-mcp") is True
    assert calls["endpoint"] == "http://collector:4318/v1/traces"
    assert calls["resource"] == {"service.name": "kubeflow-mcp"}
    assert telemetry.get_tracer("unit") == "tracer:unit"


def test_setup_tracing_sets_exporter_timeout_in_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """OTLPSpanExporter takes seconds; only BatchSpanProcessor takes milliseconds."""
    calls: dict[str, object] = {}

    class _FakeProvider:
        def __init__(self, resource: object) -> None:
            self._processors: list[object] = []

        def add_span_processor(self, processor: object) -> None:
            self._processors.append(processor)

        def shutdown(self) -> None:
            pass

    class _FakeResource:
        @staticmethod
        def create(data: dict[str, str]) -> dict[str, str]:
            return data

    class _FakeBatchProcessor:
        def __init__(self, exporter: object, **kwargs) -> None:
            self.exporter = exporter
            calls["export_timeout_millis"] = kwargs.get("export_timeout_millis")

    class _FakeExporter:
        def __init__(self, endpoint: str, **kwargs) -> None:
            self.endpoint = endpoint
            calls["timeout"] = kwargs.get("timeout")

    fake_trace = SimpleNamespace(
        set_tracer_provider=lambda provider: None,
        get_tracer=lambda name: f"tracer:{name}",
        get_tracer_provider=lambda: object(),
    )

    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_endpoint", None, raising=False)
    monkeypatch.setattr(telemetry, "Resource", _FakeResource, raising=False)
    monkeypatch.setattr(telemetry, "TracerProvider", _FakeProvider, raising=False)
    monkeypatch.setattr(telemetry, "BatchSpanProcessor", _FakeBatchProcessor, raising=False)
    monkeypatch.setattr(telemetry, "OTLPSpanExporter", _FakeExporter, raising=False)
    monkeypatch.setattr(telemetry, "_otel_trace", fake_trace, raising=False)

    assert telemetry.setup_tracing("http://collector:4318/v1/traces") is True
    assert calls["timeout"] == 2
    assert calls["export_timeout_millis"] == 2000


def test_setup_tracing_treats_whitespace_endpoint_as_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_endpoint", None, raising=False)
    assert telemetry.setup_tracing("   ") is False


def test_setup_tracing_falls_back_to_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """setup_tracing() reads OTEL_EXPORTER_OTLP_ENDPOINT when endpoint is None."""
    calls: dict[str, object] = {}

    class _FakeBatchProcessor:
        def __init__(self, exporter: object, **kwargs) -> None:
            self.exporter = exporter

    class _FakeExporter:
        def __init__(self, endpoint: str, **kwargs) -> None:
            calls["endpoint"] = endpoint

    class _FakeProvider:
        def __init__(self, resource: object) -> None:
            pass

        def add_span_processor(self, processor: object) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class _FakeResource:
        @staticmethod
        def create(data: dict[str, str]) -> dict[str, str]:
            return data

    fake_trace = SimpleNamespace()
    fake_trace.set_tracer_provider = lambda _p: None
    fake_trace.get_tracer = lambda _name: "tracer"
    fake_trace.get_tracer_provider = lambda: object()

    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_endpoint", None, raising=False)
    monkeypatch.setattr(telemetry, "Resource", _FakeResource, raising=False)
    monkeypatch.setattr(telemetry, "TracerProvider", _FakeProvider, raising=False)
    monkeypatch.setattr(telemetry, "BatchSpanProcessor", _FakeBatchProcessor, raising=False)
    monkeypatch.setattr(telemetry, "OTLPSpanExporter", _FakeExporter, raising=False)
    monkeypatch.setattr(telemetry, "_otel_trace", fake_trace, raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://env-collector:4318")

    assert telemetry.setup_tracing(endpoint=None) is True
    assert calls["endpoint"] == "http://env-collector:4318/v1/traces"


def test_setup_tracing_rejects_invalid_endpoint() -> None:
    with pytest.raises(ValueError, match="Invalid OpenTelemetry endpoint"):
        telemetry.setup_tracing("localhost:4318/v1/traces")


def test_normalize_endpoint_preserves_query_parameters() -> None:
    assert (
        telemetry._normalize_and_validate_endpoint("https://collector.example.com?tenant=demo")
        == "https://collector.example.com/v1/traces?tenant=demo"
    )


def test_setup_tracing_reuses_existing_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    class _ExistingProvider:
        def __init__(self) -> None:
            self.processors: list[object] = []

        def add_span_processor(self, processor: object) -> None:
            self.processors.append(processor)
            calls["processor"] = processor

    class _FakeBatchProcessor:
        def __init__(self, exporter: object, **kwargs) -> None:
            self.exporter = exporter

    class _FakeExporter:
        def __init__(self, endpoint: str, **kwargs) -> None:
            calls["endpoint"] = endpoint

    provider = _ExistingProvider()
    fake_trace = SimpleNamespace()
    fake_trace.get_tracer_provider = lambda: provider
    fake_trace.get_tracer = lambda _name: "tracer"
    fake_trace.set_tracer_provider = lambda _provider: calls.update({"set_called": True})

    monkeypatch.setattr(telemetry, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_tracing_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_endpoint", None, raising=False)
    monkeypatch.setattr(telemetry, "BatchSpanProcessor", _FakeBatchProcessor, raising=False)
    monkeypatch.setattr(telemetry, "OTLPSpanExporter", _FakeExporter, raising=False)
    monkeypatch.setattr(telemetry, "_otel_trace", fake_trace, raising=False)

    assert telemetry.setup_tracing("http://collector:4318/v1/traces", "kubeflow-mcp") is True
    assert calls["endpoint"] == "http://collector:4318/v1/traces"
    assert "processor" in calls
    assert "set_called" not in calls


class _FakeMeterProvider:
    """Stands in for the SDK MeterProvider in metrics setup tests."""

    def __init__(self, resource: object = None, metric_readers: list | None = None) -> None:
        self.resource = resource
        self.metric_readers = list(metric_readers or [])

    def shutdown(self) -> None:
        pass


class _ReaderSpy:
    """Counts reader construction, which has global side effects in the real SDK."""

    def __init__(self) -> None:
        self.prometheus_built = 0
        self.periodic_built = 0

    @property
    def total(self) -> int:
        return self.prometheus_built + self.periodic_built


def _install_fake_metrics(
    monkeypatch: pytest.MonkeyPatch,
    calls: dict[str, object],
    *,
    prometheus_available: bool = True,
    current_provider: object | None = None,
) -> _ReaderSpy:
    """Point the metrics setup path at fakes and reset module state."""
    spy = _ReaderSpy()

    class _FakePrometheusReader:
        def __init__(self) -> None:
            spy.prometheus_built += 1

    class _FakePeriodicReader:
        def __init__(self, exporter: object, **kwargs: object) -> None:
            self.exporter = exporter
            spy.periodic_built += 1

    class _FakeMetricExporter:
        def __init__(self, endpoint: str, **kwargs: object) -> None:
            self.endpoint = endpoint
            self.timeout = kwargs.get("timeout")

    class _FakeResource:
        @staticmethod
        def create(data: dict[str, str]) -> dict[str, str]:
            return data

    fake_metrics = SimpleNamespace(
        get_meter_provider=lambda: current_provider if current_provider is not None else object(),
        set_meter_provider=lambda provider: calls.update({"provider": provider}),
        get_meter=lambda name: f"meter:{name}",
    )

    monkeypatch.setattr(telemetry, "_METRICS_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "_PROMETHEUS_AVAILABLE", prometheus_available)
    monkeypatch.setattr(telemetry, "_metrics_initialized", False)
    monkeypatch.setattr(telemetry, "_configured_metrics_endpoint", None, raising=False)
    monkeypatch.setattr(telemetry, "_prometheus_enabled", False, raising=False)
    monkeypatch.setattr(telemetry, "Resource", _FakeResource, raising=False)
    monkeypatch.setattr(telemetry, "MeterProvider", _FakeMeterProvider, raising=False)
    monkeypatch.setattr(telemetry, "PrometheusMetricReader", _FakePrometheusReader, raising=False)
    monkeypatch.setattr(
        telemetry, "PeriodicExportingMetricReader", _FakePeriodicReader, raising=False
    )
    monkeypatch.setattr(telemetry, "OTLPMetricExporter", _FakeMetricExporter, raising=False)
    monkeypatch.setattr(telemetry, "_otel_api_metrics", fake_metrics, raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    return spy


def test_get_meter_returns_api_meter() -> None:
    """get_meter() defers to the OTel API, which no-ops until a provider is set."""
    meter = telemetry.get_meter("test")
    counter = meter.create_counter("kubeflow_mcp_unit_test_total")
    counter.add(1, {"tool": "x"})
    meter.create_histogram("kubeflow_mcp_unit_test_duration").record(1.5)


def test_setup_metrics_noop_when_metrics_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "_METRICS_AVAILABLE", False)
    monkeypatch.setattr(telemetry, "_metrics_initialized", False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert telemetry.setup_metrics() is False
    assert telemetry.metrics_enabled() is False


def test_setup_metrics_logs_install_command_when_metrics_unavailable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(telemetry, "_METRICS_AVAILABLE", False)
    monkeypatch.setattr(telemetry, "_metrics_initialized", False)

    with caplog.at_level(logging.WARNING, logger=telemetry.__name__):
        assert telemetry.setup_metrics("http://collector:4318/v1/metrics") is False

    assert "uv sync --group otel" in caplog.text


def test_setup_metrics_returns_false_when_no_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """No OTLP endpoint and Prometheus disabled means there is nothing to configure."""
    calls: dict[str, object] = {}
    spy = _install_fake_metrics(monkeypatch, calls)

    assert telemetry.setup_metrics(enable_prometheus=False) is False
    assert "provider" not in calls
    assert spy.total == 0
    assert telemetry.metrics_enabled() is False


def test_setup_metrics_configures_prometheus_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}
    spy = _install_fake_metrics(monkeypatch, calls)

    assert telemetry.setup_metrics(service_name="kubeflow-mcp") is True

    provider = calls["provider"]
    assert isinstance(provider, _FakeMeterProvider)
    assert provider.resource == {"service.name": "kubeflow-mcp"}
    assert spy.prometheus_built == 1
    assert spy.periodic_built == 0
    assert telemetry.metrics_enabled() is True
    assert telemetry.prometheus_enabled() is True


def test_setup_metrics_adds_otlp_reader_with_metrics_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base URL gets the OTLP metrics path, not the trace path."""
    calls: dict[str, object] = {}
    spy = _install_fake_metrics(monkeypatch, calls)

    assert telemetry.setup_metrics("http://collector:4318") is True

    readers = calls["provider"].metric_readers
    assert spy.prometheus_built == 1
    assert spy.periodic_built == 1
    exporter = readers[1].exporter
    assert exporter.endpoint == "http://collector:4318/v1/metrics"
    assert exporter.timeout == 2


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("http://collector:4318/v1/traces", "http://collector:4318/v1/metrics"),
        ("http://collector:4318/v1/traces/", "http://collector:4318/v1/metrics"),
        ("http://collector:4318/v1/metrics", "http://collector:4318/v1/metrics"),
        ("http://collector:4318/otlp", "http://collector:4318/otlp/v1/metrics"),
        ("http://collector:4318/otlp/", "http://collector:4318/otlp/v1/metrics"),
        ("http://collector:4318/otlp/v1/traces", "http://collector:4318/otlp/v1/metrics"),
        ("https://collector/otlp?tenant=demo", "https://collector/otlp/v1/metrics?tenant=demo"),
    ],
)
@pytest.mark.parametrize("from_env", [False, True])
def test_setup_metrics_derives_metrics_url(
    monkeypatch: pytest.MonkeyPatch, configured: str, expected: str, from_env: bool
) -> None:
    """Trace URLs and base paths both resolve to the metrics signal URL."""
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls, prometheus_available=False)
    if from_env:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", configured)

    assert telemetry.setup_metrics(None if from_env else configured) is True

    assert calls["provider"].metric_readers[0].exporter.endpoint == expected


def test_setup_metrics_falls_back_to_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls, prometheus_available=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://env-collector:4318")

    assert telemetry.setup_metrics(endpoint=None) is True

    readers = calls["provider"].metric_readers
    assert len(readers) == 1
    assert readers[0].exporter.endpoint == "http://env-collector:4318/v1/metrics"
    assert telemetry.prometheus_enabled() is False


def test_setup_metrics_warns_when_prometheus_exporter_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls, prometheus_available=False)

    with caplog.at_level(logging.WARNING, logger=telemetry.__name__):
        assert telemetry.setup_metrics() is False

    assert "uv sync --group otel" in caplog.text


def test_setup_metrics_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second call does not build a second provider or more readers."""
    calls: dict[str, object] = {}
    spy = _install_fake_metrics(monkeypatch, calls)

    assert telemetry.setup_metrics("http://collector:4318") is True
    first_provider = calls["provider"]
    built_once = spy.total

    assert telemetry.setup_metrics("http://other-collector:4318") is True
    assert calls["provider"] is first_provider
    assert spy.total == built_once


def test_setup_metrics_warns_on_conflicting_endpoint(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls)

    assert telemetry.setup_metrics("http://collector:4318") is True
    with caplog.at_level(logging.WARNING, logger=telemetry.__name__):
        assert telemetry.setup_metrics("http://other-collector:4318") is True

    assert "Metrics already initialized" in caplog.text


def test_setup_metrics_keeps_existing_global_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """An SDK meter provider installed by the host application is left alone."""
    calls: dict[str, object] = {}
    existing = _FakeMeterProvider()
    _install_fake_metrics(monkeypatch, calls, current_provider=existing)

    assert telemetry.setup_metrics("http://collector:4318") is True
    assert "provider" not in calls
    assert telemetry.metrics_enabled() is True
    assert telemetry.prometheus_enabled() is False


def test_setup_metrics_builds_no_readers_when_provider_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readers have global side effects, so none may be built before the bail-out.

    PrometheusMetricReader registers a collector in the default prometheus_client
    registry and PeriodicExportingMetricReader starts an export thread; building
    either and then returning early would leak it.
    """
    calls: dict[str, object] = {}
    spy = _install_fake_metrics(monkeypatch, calls, current_provider=_FakeMeterProvider())

    assert telemetry.setup_metrics("http://collector:4318") is True
    assert spy.total == 0


def test_setup_metrics_names_the_setting_for_an_invalid_export_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK rejects the interval without naming the env var that set it."""
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls, prometheus_available=False)

    def _reject_interval(exporter: object, **kwargs: object) -> None:
        raise ValueError("interval value 0.0 is invalid")

    monkeypatch.setattr(telemetry, "PeriodicExportingMetricReader", _reject_interval)

    with pytest.raises(ValueError, match="OTEL_METRIC_EXPORT_INTERVAL"):
        telemetry.setup_metrics("http://collector:4318")


@pytest.mark.parametrize("failing_step", ["PeriodicExportingMetricReader", "MeterProvider"])
def test_setup_metrics_shuts_down_readers_when_setup_fails(
    monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    """A failed setup must not leave the Prometheus collector registered."""
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls)
    shut_down: list[str] = []

    class _Reader:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def shutdown(self) -> None:
            shut_down.append(type(self).__name__)

    class _PrometheusReader(_Reader):
        pass

    class _Failing:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ValueError("boom")

    monkeypatch.setattr(telemetry, "PrometheusMetricReader", _PrometheusReader)
    monkeypatch.setattr(telemetry, "PeriodicExportingMetricReader", _Reader)
    monkeypatch.setattr(telemetry, failing_step, _Failing)

    with pytest.raises(ValueError):
        telemetry.setup_metrics("http://collector:4318")

    assert "_PrometheusReader" in shut_down
    assert ("_Reader" in shut_down) is (failing_step == "MeterProvider")
    assert "provider" not in calls
    assert telemetry.metrics_enabled() is False
    assert telemetry.prometheus_enabled() is False


def test_setup_metrics_rejects_invalid_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}
    _install_fake_metrics(monkeypatch, calls)

    with pytest.raises(ValueError, match="Invalid OpenTelemetry endpoint"):
        telemetry.setup_metrics("localhost:4318/v1/metrics")


def test_resolve_endpoint_applies_signal_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both signals share one resolver, differing only in the appended path."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert (
        telemetry._resolve_endpoint("https://collector.example.com", "/v1/metrics")
        == "https://collector.example.com/v1/metrics"
    )
    assert (
        telemetry._resolve_endpoint("https://collector.example.com", "/v1/traces")
        == "https://collector.example.com/v1/traces"
    )


def test_resolve_endpoint_reads_env_var_for_either_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://env-collector:4318")
    assert (
        telemetry._resolve_endpoint(None, "/v1/metrics") == "http://env-collector:4318/v1/metrics"
    )
    assert telemetry._resolve_endpoint("  ", "/v1/traces") == "http://env-collector:4318/v1/traces"


def test_audit_wrap_sets_span_attributes_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    import kubeflow_mcp.core.server as server_mod

    span = _FakeSpan()
    tracer = _FakeTracer(span)
    breaker = _FakeBreaker()
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-123")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "ml-engineer")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: tracer)
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    def sample_tool(**_kwargs):
        return {"ok": True}

    wrapped = _audit_wrap(sample_tool)
    wrapped()

    # OTel MCP semantic conventions
    assert span.attributes["gen_ai.tool.name"] == "sample_tool"
    assert span.attributes["mcp.method.name"] == "tools/call"
    assert span.attributes["gen_ai.operation.name"] == "execute_tool"
    # FastMCP owns the SERVER span "tools/call <tool>"; ours is its INTERNAL child.
    assert tracer.last_span_name == "execute_tool sample_tool"
    # mcp.protocol.version from SDK
    from kubeflow_mcp.core.server import _MCP_PROTOCOL_VERSION

    if _MCP_PROTOCOL_VERSION:
        assert span.attributes["mcp.protocol.version"] == _MCP_PROTOCOL_VERSION
    # Custom Kubeflow enrichment
    assert span.attributes["correlation_id"] == "cid-123"
    assert span.attributes["kubeflow.persona"] == "ml-engineer"
    assert span.attributes["tool.success"] is True
    assert "tool.duration_ms" in span.attributes
    assert span.attributes["tool.args_preview"] == "{}"
    assert breaker.successes == 1
    # Verify SpanKind.INTERNAL is passed when OTel is available
    from kubeflow_mcp.core.server import SpanKind as _SpanKind

    if _SpanKind is not None:
        assert tracer.last_span_kwargs.get("kind") == _SpanKind.INTERNAL


def test_audit_wrap_sets_mcp_context_attributes(monkeypatch: pytest.MonkeyPatch) -> None:
    """ContextVars populated by middleware are reflected as span attributes."""
    import kubeflow_mcp.core.middleware as mw_mod
    import kubeflow_mcp.core.server as server_mod

    span = _FakeSpan()
    tracer = _FakeTracer(span)
    breaker = _FakeBreaker()
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-ctx")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: tracer)
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    # Simulate what AuditIdentityMiddleware does: set ContextVars
    mw_mod._request_id_var.set("42")
    mw_mod._user_id_var.set("alice@example.com")

    def sample_tool(**_kwargs):
        return {"ok": True}

    try:
        wrapped = _audit_wrap(sample_tool)
        wrapped()

        # The 2026-07-28 protocol is sessionless, so no session ID is recorded.
        assert "mcp.session.id" not in span.attributes
        assert span.attributes["mcp.request.id"] == "42"
        assert span.attributes["user.id"] == "alice@example.com"
    finally:
        # Clean up ContextVars
        mw_mod._request_id_var.set(None)
        mw_mod._user_id_var.set(None)


def test_audit_wrap_records_exception_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import kubeflow_mcp.core.server as server_mod

    span = _FakeSpan()
    breaker = _FakeBreaker()
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-123")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: _FakeTracer(span))
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    def failing_tool(**_kwargs):
        raise RuntimeError("boom")

    wrapped = _audit_wrap(failing_tool)
    with pytest.raises(RuntimeError, match="boom"):
        wrapped()

    assert span.attributes["tool.success"] is False
    assert "tool.duration_ms" in span.attributes
    assert span.attributes["error.type"] == "RuntimeError"
    assert breaker.failures == 1
    # record_exception is no longer called manually; start_as_current_span
    # auto-records it.  Instead, set_status(ERROR) must be called.
    assert len(span.exceptions) == 0
    from kubeflow_mcp.core.server import _StatusCode

    if _StatusCode is not None:
        status = span.status_code
        assert status.status_code == _StatusCode.ERROR
        assert status.description == "boom"


def test_audit_wrap_releases_probe_for_non_infrastructure_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validation error hands the probe back without counting as a success."""
    import kubeflow_mcp.core.server as server_mod

    breaker = _FakeBreaker()
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-789")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: _FakeTracer(_FakeSpan()))
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    def rejecting_tool(**_kwargs):
        return {"success": False, "error": "bad name", "error_code": ErrorCode.VALIDATION_ERROR}

    _audit_wrap(rejecting_tool)()

    assert breaker.releases == 1
    assert breaker.successes == 0
    assert breaker.failures == 0


def test_audit_wrap_records_failure_for_infrastructure_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kubeflow_mcp.core.server as server_mod

    breaker = _FakeBreaker()
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-789")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: _FakeTracer(_FakeSpan()))
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    def failing_tool(**_kwargs):
        return {"success": False, "error": "api down", "error_code": ErrorCode.SDK_ERROR}

    _audit_wrap(failing_tool)()

    assert breaker.failures == 1
    assert breaker.successes == 0
    assert breaker.releases == 0


def test_audit_wrap_not_found_during_half_open_does_not_wedge_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scenario from #221, run through a real breaker."""
    import kubeflow_mcp.core.server as server_mod
    from kubeflow_mcp.core.resilience import CircuitBreaker, CircuitState

    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=0.0, half_open_max_calls=3)
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-221")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: _FakeTracer(_FakeSpan()))
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    outcomes = iter(
        [
            {"success": False, "error": "api down", "error_code": ErrorCode.SDK_ERROR},
            {"success": True, "data": {}},
            {"success": True, "data": {}},
            {"success": False, "error": "no job", "error_code": ErrorCode.RESOURCE_NOT_FOUND},
            {"success": True, "data": {}},
        ]
    )

    def tool(**_kwargs):
        return next(outcomes)

    wrapped = _audit_wrap(tool)
    states = []
    for _ in range(5):
        wrapped()
        states.append(breaker.state)

    assert states == [
        CircuitState.OPEN,
        CircuitState.HALF_OPEN,
        CircuitState.HALF_OPEN,
        CircuitState.HALF_OPEN,
        CircuitState.CLOSED,
    ]


def test_audit_wrap_circuit_breaker_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Circuit-open path sets tool.success=False on the span before the early return."""
    import kubeflow_mcp.core.server as server_mod

    span = _FakeSpan()
    tracer = _FakeTracer(span)
    breaker = _FakeBreaker(can_execute=False)
    monkeypatch.setattr(server_mod, "_rate_limiter", None)
    monkeypatch.setattr(server_mod, "with_correlation_id", lambda: "cid-456")
    monkeypatch.setattr(server_mod, "get_effective_persona", lambda: "readonly")
    monkeypatch.setattr(server_mod, "get_tracer", lambda _name: tracer)
    monkeypatch.setattr(server_mod, "get_breaker", lambda _tool: breaker)

    def sample_tool(**_kwargs):
        return {"ok": True}

    wrapped = _audit_wrap(sample_tool)
    result = wrapped()

    assert span.attributes["tool.success"] is False
    assert "tool.duration_ms" in span.attributes
    assert "error" in result
    assert result["error_code"] == "CIRCUIT_OPEN"


# ─── Trace context propagation ──────────────────────────────────────────────

_TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
_PARENT_SPAN_ID = "00f067aa0ba902b7"
_TRACEPARENT = f"00-{_TRACE_ID}-{_PARENT_SPAN_ID}-01"


@contextmanager
def _incoming_trace_context(traceparent: str | None):
    """Attach the context a server would extract from an incoming traceparent."""
    from opentelemetry import context
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    carrier = {"traceparent": traceparent} if traceparent is not None else {}
    token = context.attach(TraceContextTextMapPropagator().extract(carrier))
    try:
        yield
    finally:
        context.detach(token)


def _log_record(message: str = "tool_call") -> logging.LogRecord:
    return logging.LogRecord("kubeflow_mcp.test", logging.INFO, __file__, 1, message, None, None)


@pytest.mark.parametrize(
    ("traceparent", "expected"),
    [
        (_TRACEPARENT, {"trace_id": _TRACE_ID, "span_id": _PARENT_SPAN_ID}),
        (None, {}),
        ("garbage", {}),
        (f"00-{'0' * 32}-{_PARENT_SPAN_ID}-01", {}),  # all-zero trace id is invalid
    ],
    ids=["valid", "missing", "malformed", "zero-trace-id"],
)
def test_current_trace_ids(traceparent, expected):
    with _incoming_trace_context(traceparent):
        assert telemetry.current_trace_ids() == expected


def test_structured_log_includes_trace_ids_only_when_a_span_is_active():
    from kubeflow_mcp.core.logging import StructuredFormatter

    formatter = StructuredFormatter()
    with _incoming_trace_context(_TRACEPARENT):
        inside = json.loads(formatter.format(_log_record()))
    outside = json.loads(formatter.format(_log_record()))

    assert inside["trace_id"] == _TRACE_ID
    assert inside["span_id"] == _PARENT_SPAN_ID
    assert "trace_id" not in outside
    assert "span_id" not in outside


def test_buffered_log_includes_trace_ids():
    from kubeflow_mcp.core.logging import BufferingHandler, get_log_buffer

    with _incoming_trace_context(_TRACEPARENT):
        BufferingHandler().emit(_log_record("buffered"))

    assert get_log_buffer()[-1]["trace_id"] == _TRACE_ID


@pytest.mark.parametrize(
    ("meta", "expected_trace_id"),
    [
        ({"traceparent": _TRACEPARENT}, _TRACE_ID),
        (None, None),
        ({"traceparent": "not-a-traceparent"}, None),
    ],
    ids=["valid", "missing", "malformed"],
)
async def test_traceparent_in_request_meta_reaches_tool_audit_log(meta, expected_trace_id):
    """The traceparent an agent sends in _meta ends up on the tool's audit log."""
    from fastmcp import Client, FastMCP

    from kubeflow_mcp.core.logging import BufferingHandler, get_log_buffer

    def traced_probe_tool() -> dict:
        """Tool used to check trace context propagation."""
        return {"success": True}

    mcp = FastMCP("trace-test")
    mcp.tool()(_audit_wrap(traced_probe_tool))
    root = logging.getLogger("kubeflow_mcp")
    handler = BufferingHandler()
    previous_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        async with Client(mcp) as client:
            await client.call_tool("traced_probe_tool", {}, meta=meta)
    finally:
        root.removeHandler(handler)
        root.setLevel(previous_level)

    audit = [e for e in get_log_buffer() if e["message"] == "tool_call"][-1]
    assert audit.get("trace_id") == expected_trace_id
