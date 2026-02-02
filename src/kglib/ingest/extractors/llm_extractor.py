from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field

from kglib.core.models import DocumentChunk, ExtractionResult, RelationMention
from kglib.audit import AuditLogger
from kglib.ingest.redaction import RedactionConfig, RedactionResult, redact_text
from kglib.llm.clients import ChatClient, OllamaClient, OpenAICompatClient
from kglib.llm.policy import resolve_endpoint_policy
from kglib.llm.resilience import CircuitBreakerConfig, RetryConfig, build_resilient_client
from kglib.llm.structured import (
    StructuredOutputSpec,
    StructuredRunner,
    StructuredRunnerConfig,
    register_spec,
)
from kglib.observability.metrics import MetricsRecorder, NullMetrics
from kglib.observability.tracing import NullTracer, Tracer


class _RelationEntity(BaseModel):
    text: str = Field(..., min_length=1)
    type: str | None = None
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)


class _RelationPredicate(BaseModel):
    type: str = Field(..., min_length=1)
    surface: str | None = None


class _RelationEvidence(BaseModel):
    text: str | None = None
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    sentence_index: int | None = Field(default=None, ge=0)


class _RelationTime(BaseModel):
    value: str = Field(..., min_length=1)
    resolution: Literal["date", "datetime", "year", "month", "quarter", "range", "unknown"]


class _RelationRow(BaseModel):
    source: _RelationEntity
    relation: _RelationPredicate
    target: _RelationEntity
    evidence: _RelationEvidence | None = None
    polarity: Literal["affirmed", "negated", "uncertain"] = "affirmed"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    time: _RelationTime | None = None


class _RelationOutput(BaseModel):
    relations: List[_RelationRow] = Field(default_factory=list)


class LLMRelationExtractor:
    _OUTPUT_SPEC = register_spec(
        "relation_extraction_v1",
        StructuredOutputSpec(
            _RelationOutput,
            list_field="relations",
            name="relation_extraction_v1",
        ),
    )

    def __init__(
        self,
        client: ChatClient | None = None,
        model: str | None = None,
        provider: str = "ollama",
        base_url: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int | None = 512,
        resilience: dict | None = None,
        metrics: MetricsRecorder | None = None,
        tracer: Tracer | None = None,
        audit: AuditLogger | None = None,
        use_resilience: bool = True,
        redact: bool = True,
        redaction: RedactionConfig | dict | None = None,
        structured_max_attempts: int = 2,
        structured_repair_attempt: bool = True,
        structured_schema_hash: str | None = None,
        endpoint_policy: dict | None = None,
        data_boundary: str | None = None,
        allow_external: bool | None = None,
    ) -> None:
        self._metrics = metrics or NullMetrics()
        self._tracer = tracer or NullTracer()
        self._redact = redact
        self._redaction = redaction
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._structured_schema_hash = structured_schema_hash
        self._runner = StructuredRunner(
            config=StructuredRunnerConfig(
                max_attempts=structured_max_attempts,
                include_repair_attempt=structured_repair_attempt,
            ),
            metrics=self._metrics,
            tracer=self._tracer,
            audit=audit,
        )
        self._endpoint_policy = resolve_endpoint_policy(
            endpoint_policy,
            data_boundary=data_boundary,
            allow_external=allow_external,
        )
        if client is not None:
            self._client = self._wrap_client(client, resilience, use_resilience)
            return

        if provider == "ollama":
            self._client = OllamaClient(
                model=model or "llama3.1",
                base_url=base_url or "http://localhost:11434",
                timeout=timeout_s,
                endpoint_policy=self._endpoint_policy,
            )
        elif provider == "openai-compat":
            self._client = OpenAICompatClient(
                model=model or "local-model",
                base_url=base_url or "http://localhost:1234/v1",
                timeout=timeout_s,
                endpoint_policy=self._endpoint_policy,
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        self._client = self._wrap_client(self._client, resilience, use_resilience)

    def extract(self, chunks: list[DocumentChunk]) -> ExtractionResult:
        relations: List[RelationMention] = []
        for chunk in chunks:
            output = self._extract_chunk(chunk)
            relations.extend(output)
        return ExtractionResult(entities=[], relations=relations)

    def _extract_chunk(self, chunk: DocumentChunk) -> List[RelationMention]:
        system = self._OUTPUT_SPEC.system_prompt(
            "You extract relationships between entities from text."
        )
        redaction_result = self._maybe_redact(chunk.text)
        user = f"Text:\\n{redaction_result.text}\\n\\nExtract relationships."
        try:
            output = self._runner.run(
                spec=self._OUTPUT_SPEC,
                client=self._client,
                system=system,
                user=user,
                required_hash=self._structured_schema_hash,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except Exception:
            return []
        mentions: List[RelationMention] = []
        for rel in output.relations:
            metadata = {
                "chunk_id": chunk.id,
                "source_id": chunk.metadata.get("source_id"),
                "schema": "relation_extraction_v1",
                "schema_hash": self._OUTPUT_SPEC.schema_hash(),
                "polarity": rel.polarity,
            }
            if rel.relation.surface:
                metadata["relation_surface"] = rel.relation.surface
            if rel.source.type:
                metadata["source_type"] = rel.source.type
            if rel.target.type:
                metadata["target_type"] = rel.target.type
            if rel.evidence:
                if rel.evidence.text:
                    metadata["evidence_text"] = rel.evidence.text
                if rel.evidence.start is not None:
                    metadata["evidence_start"] = rel.evidence.start
                if rel.evidence.end is not None:
                    metadata["evidence_end"] = rel.evidence.end
                if rel.evidence.sentence_index is not None:
                    metadata["evidence_sentence_index"] = rel.evidence.sentence_index
            if rel.confidence is not None:
                metadata["confidence"] = rel.confidence
            if rel.time:
                metadata["time_value"] = rel.time.value
                metadata["time_resolution"] = rel.time.resolution
            if redaction_result.redacted:
                metadata["redacted"] = True
                metadata["redaction_counts"] = dict(redaction_result.counts)
            mentions.append(
                RelationMention(
                    src_text=rel.source.text,
                    dst_text=rel.target.text,
                    relation=rel.relation.type,
                    metadata=metadata,
                )
            )
        return mentions

    def _maybe_redact(self, text: str) -> RedactionResult:
        if not self._redact:
            return RedactionResult(text=text, counts={})
        config = self._redaction
        if isinstance(config, dict):
            cfg = RedactionConfig(**config)
            if not cfg.rules:
                cfg = RedactionConfig.default(cfg.replacement_template)
            config = cfg
        if config is None:
            config = RedactionConfig.default()
        return redact_text(text, config)

    def _wrap_client(
        self,
        client: ChatClient,
        resilience: dict | None,
        use_resilience: bool,
    ) -> ChatClient:
        cfg = resilience or {}
        retry_cfg = RetryConfig(
            max_attempts=int(cfg.get("retry_max_attempts", 3)),
            backoff_base=float(cfg.get("retry_backoff_base", 0.5)),
            backoff_max=float(cfg.get("retry_backoff_max", 8.0)),
            jitter=float(cfg.get("retry_jitter", 0.1)),
        )
        breaker_cfg = None
        failures = int(cfg.get("circuit_breaker_failures", 5))
        if failures > 0:
            breaker_cfg = CircuitBreakerConfig(
                failure_threshold=failures,
                recovery_seconds=float(cfg.get("circuit_breaker_reset_s", 60.0)),
                half_open_successes=int(cfg.get("circuit_breaker_half_open_successes", 1)),
            )
        rate_limit = cfg.get("rate_limit_per_minute")
        max_concurrency = cfg.get("max_concurrency")
        return build_resilient_client(
            client,
            retry_config=retry_cfg,
            rate_limit_per_minute=int(rate_limit) if rate_limit is not None else None,
            max_concurrency=int(max_concurrency) if max_concurrency is not None else None,
            circuit_breaker_config=breaker_cfg,
            metrics=self._metrics,
            tracer=self._tracer,
            name="llm_extractor",
            enabled=use_resilience and bool(cfg.get("use_resilience", True)),
        )
