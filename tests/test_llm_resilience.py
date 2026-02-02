import pytest

from kglib.llm.clients import ChatMessage, ChatRequest, ChatResponse
from kglib.llm.resilience import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerOpen,
    ResilientChatClient,
    RetryConfig,
)
from kglib.observability.metrics import InMemoryMetrics


class FlakyClient:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        if self.calls < 3:
            raise TimeoutError("temporary")
        return ChatResponse(content="ok")


def test_resilient_client_retries_successfully():
    metrics = InMemoryMetrics()
    client = ResilientChatClient(
        FlakyClient(),
        retry_config=RetryConfig(max_attempts=3, backoff_base=0.0, backoff_max=0.0, jitter=0.0),
        metrics=metrics,
    )

    request = ChatRequest(messages=[ChatMessage(role="system", content="s")])
    response = client.chat(request)

    assert response.content == "ok"
    assert client._client.calls == 3
    error_count = sum(
        value for (name, _), value in metrics.counters.items() if name == "kglib.llm.chat.error"
    )
    success_count = sum(
        value for (name, _), value in metrics.counters.items() if name == "kglib.llm.chat.success"
    )
    assert error_count == 2
    assert success_count == 1


class FailingClient:
    def chat(self, request: ChatRequest) -> ChatResponse:
        raise RuntimeError("boom")


def test_circuit_breaker_opens_after_failures():
    breaker = CircuitBreaker(CircuitBreakerConfig(failure_threshold=2, recovery_seconds=60.0))
    client = ResilientChatClient(
        FailingClient(),
        retry_config=RetryConfig(max_attempts=1, backoff_base=0.0, backoff_max=0.0, jitter=0.0),
        circuit_breaker=breaker,
    )

    request = ChatRequest(messages=[ChatMessage(role="system", content="s")])
    with pytest.raises(RuntimeError):
        client.chat(request)
    with pytest.raises(RuntimeError):
        client.chat(request)
    with pytest.raises(CircuitBreakerOpen):
        client.chat(request)
