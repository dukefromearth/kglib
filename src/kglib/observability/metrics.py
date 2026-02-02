from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


def _metric_key(name: str, tags: dict[str, str] | None) -> tuple[str, tuple[tuple[str, str], ...]]:
    tag_items: tuple[tuple[str, str], ...] = ()
    if tags:
        tag_items = tuple(sorted((str(key), str(value)) for key, value in tags.items()))
    return name, tag_items


class MetricsRecorder(Protocol):
    def increment(self, name: str, value: int = 1, tags: dict[str, str] | None = None) -> None: ...

    def record(self, name: str, value: float, tags: dict[str, str] | None = None) -> None: ...


class NullMetrics(MetricsRecorder):
    def increment(self, name: str, value: int = 1, tags: dict[str, str] | None = None) -> None:
        return None

    def record(self, name: str, value: float, tags: dict[str, str] | None = None) -> None:
        return None


@dataclass
class MetricSample:
    values: list[float]

    def add(self, value: float) -> None:
        self.values.append(float(value))

    def last(self) -> float | None:
        if not self.values:
            return None
        return self.values[-1]


class InMemoryMetrics(MetricsRecorder):
    def __init__(self) -> None:
        self.counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
        self.samples: dict[tuple[str, tuple[tuple[str, str], ...]], MetricSample] = {}

    def increment(self, name: str, value: int = 1, tags: dict[str, str] | None = None) -> None:
        key = _metric_key(name, tags)
        self.counters[key] = self.counters.get(key, 0) + int(value)

    def record(self, name: str, value: float, tags: dict[str, str] | None = None) -> None:
        key = _metric_key(name, tags)
        if key not in self.samples:
            self.samples[key] = MetricSample(values=[])
        self.samples[key].add(value)

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": {f"{name}{tag_items}": value for (name, tag_items), value in self.counters.items()},
            "samples": {
                f"{name}{tag_items}": list(sample.values)
                for (name, tag_items), sample in self.samples.items()
            },
        }
