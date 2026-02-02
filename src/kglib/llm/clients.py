from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Literal, Protocol

from kglib.llm.policy import ensure_endpoint_allowed, resolve_endpoint_policy


class ChatClient(Protocol):
    capabilities: "ChatCapabilities"

    def chat(self, request: "ChatRequest") -> "ChatResponse": ...


class EmbeddingsClient(Protocol):
    def embed(self, texts: List[str]) -> List[List[float]]: ...


@dataclass(frozen=True)
class ChatCapabilities:
    supports_json_schema: bool = False
    supports_json_object: bool = False


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str


@dataclass(frozen=True)
class ChatRequest:
    messages: List[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    response_format: dict | None = None
    stream: bool = False
    model: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    content: str
    raw: dict | None = None
    model: str | None = None
    finish_reason: str | None = None
    usage: dict | None = None


class OllamaClient(ChatClient, EmbeddingsClient):
    capabilities = ChatCapabilities(supports_json_schema=True, supports_json_object=True)

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        endpoint_policy: object | None = None,
    ) -> None:
        try:
            import requests  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "requests is required. Install with: pip install 'kglib[local-llm]'"
            ) from exc
        policy = resolve_endpoint_policy(endpoint_policy)
        ensure_endpoint_allowed(base_url, policy)
        self._requests = requests
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def chat(self, request: ChatRequest) -> ChatResponse:
        url = f"{self._base_url}/api/chat"
        model = request.model or self._model
        messages = [
            {"role": msg.role, "content": msg.content} for msg in request.messages
        ]
        payload = {
            "model": model,
            "stream": False,
            "messages": messages,
        }
        if request.temperature is not None or request.max_tokens is not None:
            options: dict[str, object] = {}
            if request.temperature is not None:
                options["temperature"] = request.temperature
            if request.max_tokens is not None:
                options["num_predict"] = request.max_tokens
            payload["options"] = options
        if request.response_format is not None:
            json_schema = request.response_format.get("json_schema") or {}
            payload["format"] = json_schema.get("schema", "json")
        response = self._requests.post(url, json=payload, timeout=self._timeout)
        response.raise_for_status()
        data = response.json()
        content = data.get("message", {}).get("content", "")
        return ChatResponse(
            content=content,
            raw=data,
            model=model,
            finish_reason=data.get("done_reason"),
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self._base_url}/api/embeddings"
        vectors: List[List[float]] = []
        for text in texts:
            payload = {"model": self._model, "prompt": text}
            response = self._requests.post(url, json=payload, timeout=self._timeout)
            response.raise_for_status()
            data = response.json()
            vectors.append(data.get("embedding", []))
        return vectors


class OpenAICompatClient(ChatClient, EmbeddingsClient):
    capabilities = ChatCapabilities(supports_json_schema=True, supports_json_object=True)

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "local",
        timeout: float = 120.0,
        endpoint_policy: object | None = None,
    ) -> None:
        try:
            import requests  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "requests is required. Install with: pip install 'kglib[local-llm]'"
            ) from exc
        policy = resolve_endpoint_policy(endpoint_policy)
        ensure_endpoint_allowed(base_url, policy)
        self._requests = requests
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def chat(self, request: ChatRequest) -> ChatResponse:
        url = f"{self._base_url}/chat/completions"
        model = request.model or self._model
        messages = [
            {"role": msg.role, "content": msg.content} for msg in request.messages
        ]
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        payload["stream"] = request.stream
        headers = {"Authorization": f"Bearer {self._api_key}"}
        response = self._requests.post(url, headers=headers, json=payload, timeout=self._timeout)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        return ChatResponse(
            content=content,
            raw=data,
            model=data.get("model", model),
            finish_reason=choice.get("finish_reason"),
            usage=data.get("usage"),
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self._base_url}/embeddings"
        payload = {"model": self._model, "input": texts}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        response = self._requests.post(url, headers=headers, json=payload, timeout=self._timeout)
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data.get("data", [])]


def extract_json_block(text: str) -> str:
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def safe_json_loads(text: str) -> object:
    try:
        return json.loads(text)
    except Exception:
        cleaned = extract_json_block(text)
        return json.loads(cleaned)
