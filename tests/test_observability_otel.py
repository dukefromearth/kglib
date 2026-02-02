import pytest

pytest.importorskip("opentelemetry")

from kglib.observability.opentelemetry import (
    OTelMetricsRecorder,
    OTelTracer,
    configure_metrics,
    configure_tracing,
)


def test_otel_tracer_and_metrics_smoke():
    configure_tracing(service_name="kglib-test", exporter="noop")
    configure_metrics(service_name="kglib-test", exporter="noop", export_interval_s=0.1)

    tracer = OTelTracer("kglib.test")
    with tracer.span("ingest.parse", {"path": "doc.txt"}):
        pass

    metrics = OTelMetricsRecorder("kglib.test")
    metrics.increment("kglib.test.counter", tags={"status": "ok"})
    metrics.record("kglib.test.latency_ms", 12.3)
