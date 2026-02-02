from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from random import random
from threading import Lock, Semaphore
from time import monotonic, sleep
from typing import Callable, Iterator

from kglib.llm.clients import ChatClient, ChatRequest, ChatResponse
from kglib.observability.metrics import MetricsRecorder, NullMetrics
from kglib.observability.tracing import NullTracer, Tracer


class LLMError(RuntimeError):
    """Base error for LLM resilience handling."""


class CircuitBreakerOpen(LLMError):
    """Raised when circuit breaker is open and calls are blocked."""


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 3
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    jitter: float = 0.1
    retry_on: Callable[[BaseException], bool] | None = None


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_seconds: float = 60.0
    half_open_successes: int = 1


class CircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig) -> None:
        self._config = config
        self._lock = Lock()
        self._state = "closed"
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_successes = 0

    def allow(self) -> bool:
        with self._lock:
            if self._state == "open":
                if self._opened_at is None:
                    return False
                if monotonic() - self._opened_at >= self._config.recovery_seconds:
                    self._state = "half-open"
                    self._half_open_successes = 0
                    return True
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            if self._state == "half-open":
                self._half_open_successes += 1
                if self._half_open_successes >= self._config.half_open_successes:
                    self._state = "closed"
                    self._failures = 0
                    self._opened_at = None
            else:
                self._failures = 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state == "half-open":
                self._state = "open"
                self._opened_at = monotonic()
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= self._config.failure_threshold:
                self._state = "open"
                self._opened_at = monotonic()
                self._failures = 0

    @property
    def state(self) -> str:
        return self._state


class RateLimiter:
    def __init__(self, max_per_minute: int) -> None:
        if max_per_minute <= 0:
            raise ValueError("max_per_minute must be positive")
        self._max = max_per_minute
        self._interval = 60.0
        self._timestamps: list[float] = []
        self._lock = Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = monotonic()
                self._timestamps = [t for t in self._timestamps if now - t < self._interval]
                if len(self._timestamps) < self._max:
                    self._timestamps.append(now)
                    return
                oldest = min(self._timestamps) if self._timestamps else now
                sleep_for = max(0.0, self._interval - (now - oldest))
            if sleep_for:
                sleep(sleep_for)


class ConcurrencyLimiter:
    def __init__(self, max_inflight: int) -> None:
        if max_inflight <= 0:
            raise ValueError("max_inflight must be positive")
        self._sem = Semaphore(max_inflight)

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._sem.acquire()
        try:
            yield None
        finally:
            self._sem.release()


class ResilientChatClient(ChatClient):
    def __init__(
        self,
        client: ChatClient,
        *,
        retry_config: RetryConfig | None = None,
        rate_limiter: RateLimiter | None = None,
        concurrency_limiter: ConcurrencyLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        metrics: MetricsRecorder | None = None,
        tracer: Tracer | None = None,
        name: str = "llm",
    ) -> None:
        self._client = client
        self.capabilities = getattr(client, "capabilities", None)
        self._retry = retry_config or RetryConfig()
        self._rate = rate_limiter
        self._concurrency = concurrency_limiter
        self._breaker = circuit_breaker
        self._metrics = metrics or NullMetrics()
        self._tracer = tracer or NullTracer()
        self._name = name

    def chat(self, request: ChatRequest) -> ChatResponse:
        if self._breaker and not self._breaker.allow():
            self._metrics.increment(
                "kglib.llm.circuit.open",
                tags={"client": self._name, "state": self._breaker.state},
            )
            raise CircuitBreakerOpen(f"Circuit breaker open for {self._name}")

        if self._rate:
            wait_start = monotonic()
            self._rate.acquire()
            wait_ms = (monotonic() - wait_start) * 1000.0
            if wait_ms > 0:
                self._metrics.record(
                    "kglib.llm.rate_limit.wait_ms",
                    wait_ms,
                    tags={"client": self._name},
                )

        slot = self._concurrency.slot() if self._concurrency else _null_slot()
        with slot:
            last_exc: BaseException | None = None
            for attempt in range(1, max(1, self._retry.max_attempts) + 1):
                with self._tracer.span(
                    "llm.chat",
                    {"client": self._name, "attempt": attempt},
                ):
                    start = monotonic()
                    try:
                        response = self._client.chat(request)
                        duration_ms = (monotonic() - start) * 1000.0
                        self._metrics.record(
                            "kglib.llm.chat.latency_ms",
                            duration_ms,
                            tags={"client": self._name, "attempt": str(attempt)},
                        )
                        self._metrics.increment(
                            "kglib.llm.chat.success",
                            tags={"client": self._name},
                        )
                        if attempt > 1:
                            self._metrics.increment(
                                "kglib.llm.chat.retry_success",
                                tags={"client": self._name, "attempt": str(attempt)},
                            )
                        if self._breaker:
                            self._breaker.record_success()
                        return response
                    except Exception as exc:  # noqa: BLE001 - preserve caller exception
                        last_exc = exc
                        duration_ms = (monotonic() - start) * 1000.0
                        self._metrics.record(
                            "kglib.llm.chat.latency_ms",
                            duration_ms,
                            tags={
                                "client": self._name,
                                "attempt": str(attempt),
                                "status": "error",
                            },
                        )
                        self._metrics.increment(
                            "kglib.llm.chat.error",
                            tags={"client": self._name, "error": type(exc).__name__},
                        )
                        if attempt >= max(1, self._retry.max_attempts) or not _should_retry(
                            exc, self._retry
                        ):
                            if self._breaker:
                                self._breaker.record_failure()
                            raise
                        backoff = _compute_backoff(self._retry, attempt)
                        if backoff > 0:
                            sleep(backoff)
            if self._breaker:
                self._breaker.record_failure()
            raise LLMError("LLM call failed") from last_exc


@contextmanager
def _null_slot() -> Iterator[None]:
    yield None


def _compute_backoff(cfg: RetryConfig, attempt: int) -> float:
    base = cfg.backoff_base * (2 ** (attempt - 1))
    if cfg.jitter:
        base *= 1.0 + (random() * cfg.jitter)
    return min(base, cfg.backoff_max)


def _should_retry(exc: BaseException, cfg: RetryConfig) -> bool:
    if cfg.retry_on is not None:
        return bool(cfg.retry_on(exc))
    try:
        import requests  # type: ignore

        if isinstance(exc, requests.exceptions.RequestException):
            return True
    except Exception:
        pass
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


def build_resilient_client(
    client: ChatClient,
    *,
    retry_config: RetryConfig | None = None,
    rate_limit_per_minute: int | None = None,
    max_concurrency: int | None = None,
    circuit_breaker_config: CircuitBreakerConfig | None = None,
    metrics: MetricsRecorder | None = None,
    tracer: Tracer | None = None,
    name: str = "llm",
    enabled: bool = True,
) -> ChatClient:
    if not enabled:
        return client
    rate_limiter = RateLimiter(rate_limit_per_minute) if rate_limit_per_minute else None
    concurrency = ConcurrencyLimiter(max_concurrency) if max_concurrency else None
    breaker = CircuitBreaker(circuit_breaker_config) if circuit_breaker_config else None
    return ResilientChatClient(
        client,
        retry_config=retry_config,
        rate_limiter=rate_limiter,
        concurrency_limiter=concurrency,
        circuit_breaker=breaker,
        metrics=metrics,
        tracer=tracer,
        name=name,
    )
