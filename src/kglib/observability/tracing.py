from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Any, Iterator, Protocol


class Tracer(Protocol):
    def span(self, name: str, attrs: dict[str, Any] | None = None) -> Iterator["SpanEvent"]: ...


@dataclass
class SpanEvent:
    name: str
    start: float
    end: float
    duration_ms: float
    status: str
    attrs: dict[str, Any]
    error: str | None = None


class NullTracer(Tracer):
    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None) -> Iterator[SpanEvent]:
        yield SpanEvent(
            name=name,
            start=0.0,
            end=0.0,
            duration_ms=0.0,
            status="noop",
            attrs=attrs or {},
            error=None,
        )


class InMemoryTracer(Tracer):
    def __init__(self) -> None:
        self.spans: list[SpanEvent] = []

    @contextmanager
    def span(self, name: str, attrs: dict[str, Any] | None = None) -> Iterator[SpanEvent]:
        start = monotonic()
        error: str | None = None
        status = "ok"
        try:
            yield SpanEvent(
                name=name,
                start=start,
                end=start,
                duration_ms=0.0,
                status="running",
                attrs=attrs or {},
                error=None,
            )
        except Exception as exc:
            status = "error"
            error = repr(exc)
            raise
        finally:
            end = monotonic()
            self.spans.append(
                SpanEvent(
                    name=name,
                    start=start,
                    end=end,
                    duration_ms=(end - start) * 1000.0,
                    status=status,
                    attrs=attrs or {},
                    error=error,
                )
            )
