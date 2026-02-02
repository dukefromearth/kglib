from __future__ import annotations

from contextlib import contextmanager
from time import monotonic
from typing import Any, Iterator

from kglib.observability.tracing import SpanEvent, Tracer
from kglib.observability.metrics import MetricsRecorder


def _require_otel() -> None:
    try:
        import opentelemetry  # noqa: F401
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "OpenTelemetry is not installed. Install with: pip install 'kglib[observability]'"
        ) from exc


def configure_tracing(
    *,
    service_name: str = "kglib",
    exporter: str = "console",
) -> None:
    """Configure OpenTelemetry tracing with a basic SDK provider."""
    _require_otel()
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    if trace.get_tracer_provider().__class__ is TracerProvider:
        return
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    if exporter in {"none", "noop"}:
        trace.set_tracer_provider(provider)
        return
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported exporter: {exporter}")
    trace.set_tracer_provider(provider)


def configure_metrics(
    *,
    service_name: str = "kglib",
    exporter: str = "console",
    export_interval_s: float = 10.0,
) -> None:
    """Configure OpenTelemetry metrics with a basic SDK provider."""
    _require_otel()
    from opentelemetry import metrics
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource

    if metrics.get_meter_provider().__class__ is MeterProvider:
        return
    resource = Resource.create({"service.name": service_name})
    if exporter in {"none", "noop"}:
        provider = MeterProvider(resource=resource)
    else:
        if exporter != "console":  # pragma: no cover - defensive
            raise ValueError(f"Unsupported exporter: {exporter}")
        reader = PeriodicExportingMetricReader(
            ConsoleMetricExporter(), export_interval_millis=int(export_interval_s * 1000)
        )
        provider = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(provider)


class OTelTracer(Tracer):
    def __init__(self, name: str = "kglib") -> None:
        _require_otel()
        from opentelemetry import trace

        self._tracer = trace.get_tracer(name)

    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None) -> Iterator[SpanEvent]:
        start = monotonic()
        error: str | None = None
        status = "ok"
        with self._tracer.start_as_current_span(name) as span:
            if attrs:
                span.set_attributes(attrs)
            event = SpanEvent(
                name=name,
                start=start,
                end=start,
                duration_ms=0.0,
                status="running",
                attrs=attrs or {},
                error=None,
            )
            try:
                yield event
            except Exception as exc:  # noqa: BLE001
                status = "error"
                error = repr(exc)
                span.record_exception(exc)
                raise
            finally:
                end = monotonic()
                event.end = end
                event.duration_ms = (end - start) * 1000.0
                event.status = status
                event.error = error


class OTelMetricsRecorder(MetricsRecorder):
    def __init__(self, name: str = "kglib") -> None:
        _require_otel()
        from opentelemetry import metrics

        self._meter = metrics.get_meter(name)
        self._counters: dict[tuple[str, tuple[str, ...]], Any] = {}
        self._histograms: dict[tuple[str, tuple[str, ...]], Any] = {}

    def increment(self, name: str, value: int = 1, tags: dict[str, str] | None = None) -> None:
        counter = self._get_counter(name, tags)
        counter.add(int(value), attributes=tags or {})

    def record(self, name: str, value: float, tags: dict[str, str] | None = None) -> None:
        histogram = self._get_histogram(name, tags)
        histogram.record(float(value), attributes=tags or {})

    def _get_counter(self, name: str, tags: dict[str, str] | None) -> Any:
        key = (name, tuple(sorted((tags or {}).keys())))
        if key not in self._counters:
            self._counters[key] = self._meter.create_counter(name)
        return self._counters[key]

    def _get_histogram(self, name: str, tags: dict[str, str] | None) -> Any:
        key = (name, tuple(sorted((tags or {}).keys())))
        if key not in self._histograms:
            self._histograms[key] = self._meter.create_histogram(name)
        return self._histograms[key]
