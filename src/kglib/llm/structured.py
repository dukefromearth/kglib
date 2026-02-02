from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from kglib.audit import AuditLogger, NullAuditLogger
from kglib.llm.clients import ChatMessage, ChatRequest, ChatResponse, safe_json_loads
from kglib.observability.metrics import MetricsRecorder, NullMetrics
from kglib.observability.tracing import NullTracer, Tracer

T = TypeVar("T", bound=BaseModel)

_SPEC_REGISTRY: dict[str, "StructuredOutputSpec"] = {}


@dataclass(frozen=True)
class StructuredOutputSpec(Generic[T]):
    """Reusable helper for schema-first LLM outputs backed by Pydantic."""

    model: type[T]
    list_field: str | None = None
    name: str | None = None

    def json_schema(self) -> dict:
        return self.model.model_json_schema()

    def schema_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.json_schema(), indent=indent, ensure_ascii=True)

    def schema_hash(self) -> str:
        payload = json.dumps(self.json_schema(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return sha256(payload.encode("utf-8")).hexdigest()

    def system_prompt(self, task: str) -> str:
        schema = self.schema_json()
        return (
            f"{task} "
            "Return ONLY valid JSON matching this schema. "
            "Do not wrap the response in markdown or code fences. "
            f"JSON Schema:\n{schema}"
        )

    def response_format(self) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.name or self.model.__name__,
                "schema": self.json_schema(),
            },
        }

    def build_request(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> ChatRequest:
        return ChatRequest(
            messages=[
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=user),
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=self.response_format(),
            stream=False,
            model=model,
        )

    def parse(self, text: str) -> T:
        parsed = safe_json_loads(text)
        if isinstance(parsed, list):
            if self.list_field is None:
                raise ValueError("List response without list_field mapping.")
            parsed = {self.list_field: parsed}
        return self.model.model_validate(parsed)

    def parse_optional(self, text: str) -> T | None:
        try:
            return self.parse(text)
        except (ValueError, ValidationError, TypeError):
            return None


def register_spec(name: str, spec: "StructuredOutputSpec") -> "StructuredOutputSpec":
    if not name:
        raise ValueError("Structured output spec name is required.")
    _SPEC_REGISTRY[name] = spec
    return spec


def registered_specs() -> dict[str, "StructuredOutputSpec"]:
    return dict(_SPEC_REGISTRY)


@dataclass(frozen=True)
class StructuredRunnerConfig:
    max_attempts: int = 2
    include_repair_attempt: bool = True
    allow_truncated: bool = False
    truncation_max_tokens_multiplier: float = 2.0


class StructuredOutputError(RuntimeError):
    """Raised when structured output cannot be produced/validated."""


class StructuredRunner:
    def __init__(
        self,
        *,
        config: StructuredRunnerConfig | None = None,
        metrics: MetricsRecorder | None = None,
        tracer: Tracer | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self._config = config or StructuredRunnerConfig()
        self._metrics = metrics or NullMetrics()
        self._tracer = tracer or NullTracer()
        self._audit = audit or NullAuditLogger()

    def run(
        self,
        *,
        spec: StructuredOutputSpec[T],
        client,
        system: str,
        user: str,
        required_hash: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> T:
        spec_hash = spec.schema_hash()
        if required_hash and required_hash != spec_hash:
            self._audit.log(
                "llm_structured",
                "deny",
                {
                    "reason": "schema_hash_mismatch",
                    "spec": spec.name or spec.model.__name__,
                    "expected_hash": required_hash,
                    "actual_hash": spec_hash,
                },
            )
            raise StructuredOutputError("Structured output schema hash mismatch.")
        if not getattr(client, "capabilities", None) or not client.capabilities.supports_json_schema:
            self._audit.log(
                "llm_structured",
                "deny",
                {"reason": "schema_unsupported", "spec": spec.name or spec.model.__name__},
            )
            raise StructuredOutputError("LLM client does not support JSON schema responses.")

        last_response: ChatResponse | None = None
        attempts = max(1, self._config.max_attempts)
        current_max_tokens = max_tokens
        for attempt in range(1, attempts + 1):
            with self._tracer.span(
                "llm.structured",
                {"attempt": attempt, "spec": spec.name or spec.model.__name__},
            ):
                request = spec.build_request(
                    system=system,
                    user=user,
                    temperature=temperature,
                    max_tokens=current_max_tokens,
                    model=model,
                )
                if (
                    attempt == attempts
                    and self._config.include_repair_attempt
                    and last_response is not None
                ):
                    request = ChatRequest(
                        messages=[
                            ChatMessage(role="system", content=system),
                            ChatMessage(role="user", content=user),
                            ChatMessage(role="assistant", content=last_response.content),
                            ChatMessage(
                                role="user",
                                content=(
                                    "The previous response was invalid. "
                                    "Return ONLY a valid JSON object matching the schema."
                                ),
                            ),
                        ],
                        temperature=temperature,
                        max_tokens=current_max_tokens,
                        response_format=spec.response_format(),
                        stream=False,
                        model=model,
                    )
                    self._metrics.increment("kglib.llm.structured.repair")
                response = client.chat(request)
                last_response = response
                if response.finish_reason == "length" and not self._config.allow_truncated:
                    self._metrics.increment("kglib.llm.structured.truncated")
                    self._audit.log(
                        "llm_structured",
                        "truncated",
                        {"spec": spec.name or spec.model.__name__, "attempt": attempt},
                    )
                    if (
                        current_max_tokens is not None
                        and attempt < attempts
                        and self._config.truncation_max_tokens_multiplier > 1
                    ):
                        bumped = int(
                            max(1, current_max_tokens * self._config.truncation_max_tokens_multiplier)
                        )
                        if bumped > current_max_tokens:
                            current_max_tokens = bumped
                            continue
                parsed = spec.parse_optional(response.content)
                if parsed is not None:
                    self._metrics.increment("kglib.llm.structured.success")
                    self._audit.log(
                        "llm_structured",
                        "ok",
                        {
                            "spec": spec.name or spec.model.__name__,
                            "attempt": attempt,
                            "schema_hash": spec_hash,
                        },
                    )
                    return parsed
                self._metrics.increment(
                    "kglib.llm.structured.invalid",
                    tags={"attempt": str(attempt)},
                )
                self._audit.log(
                    "llm_structured",
                    "invalid",
                    {
                        "spec": spec.name or spec.model.__name__,
                        "attempt": attempt,
                        "schema_hash": spec_hash,
                    },
                )

        self._audit.log(
            "llm_structured",
            "error",
            {
                "spec": spec.name or spec.model.__name__,
                "attempts": attempts,
                "schema_hash": spec_hash,
            },
        )
        raise StructuredOutputError("Failed to obtain valid structured output.")
