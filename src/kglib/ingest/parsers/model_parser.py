from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Iterable, List

from pydantic import BaseModel, Field

from kglib.core.models import DocumentChunk
from kglib.audit import AuditLogger
from kglib.ingest.parsers.utils import base_chunk_metadata, merge_chunk_metadata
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


class _ChunkRow(BaseModel):
    text: str = Field(..., min_length=1)
    title: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class _ChunkOutput(BaseModel):
    chunks: List[_ChunkRow] = Field(default_factory=list)


@dataclass
class ModelParserConfig:
    provider: str = "openai-compat"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    timeout_s: float = 120.0
    temperature: float = 0.0
    max_tokens: int | None = 1024
    allow_llm: bool = False
    data_boundary: str = "local"
    allow_external: bool = False
    endpoint_policy: dict | None = None
    max_chars: int = 120_000
    max_chunks: int = 64
    include_titles: bool = True
    include_line_numbers: bool = False
    system_prompt: str | None = None
    retry_max_attempts: int = 3
    retry_backoff_base: float = 0.5
    retry_backoff_max: float = 8.0
    retry_jitter: float = 0.1
    rate_limit_per_minute: int | None = None
    max_concurrency: int | None = None
    circuit_breaker_failures: int = 5
    circuit_breaker_reset_s: float = 60.0
    circuit_breaker_half_open_successes: int = 1
    use_resilience: bool = True
    strict_validation: bool = True
    min_coverage: float | None = None
    consistency_runs: int = 1
    redact: bool = True
    redaction: RedactionConfig | None = None
    fallback_parser: str | None = "text"
    fallback_parser_config: dict | None = None
    metrics: MetricsRecorder | None = None
    tracer: Tracer | None = None
    structured_max_attempts: int = 2
    structured_repair_attempt: bool = True
    structured_allow_truncated: bool = False
    structured_truncation_max_tokens_multiplier: float = 2.0
    audit: AuditLogger | None = None
    structured_schema_hash: str | None = None


@dataclass
class ModelParserStats:
    path: str
    success: bool
    error: str | None
    truncated: bool
    redacted: bool
    redaction_counts: dict[str, int]
    chunk_count: int
    coverage: float | None
    latency_ms: float
    fallback_used: bool
    consistency_runs: int
    consistency_variants: int
    validation_errors: list[str] = field(default_factory=list)


@dataclass
class _ValidationReport:
    valid: bool
    errors: list[str]
    coverage: float
    chunk_count: int

    @property
    def score(self) -> float:
        if not self.valid:
            return -1.0 * len(self.errors)
        return self.coverage


class ModelParser:
    """LLM-backed parser that chunks documents into structured segments."""

    _OUTPUT_SPEC = register_spec(
        "chunking_v1",
        StructuredOutputSpec(_ChunkOutput, list_field="chunks", name="chunking_v1"),
    )

    def __init__(self, client: ChatClient, config: ModelParserConfig | None = None) -> None:
        self._config = config or ModelParserConfig()
        self._metrics = self._config.metrics or NullMetrics()
        self._tracer = self._config.tracer or NullTracer()
        self._client = self._wrap_client(client)
        self._runner = StructuredRunner(
            config=StructuredRunnerConfig(
                max_attempts=self._config.structured_max_attempts,
                include_repair_attempt=self._config.structured_repair_attempt,
                allow_truncated=self._config.structured_allow_truncated,
                truncation_max_tokens_multiplier=self._config.structured_truncation_max_tokens_multiplier,
            ),
            metrics=self._metrics,
            tracer=self._tracer,
            audit=self._config.audit,
        )
        self._fallback_parser = self._build_fallback_parser()
        self.last_stats: ModelParserStats | None = None

    @classmethod
    def from_config(cls, config: dict) -> "ModelParser":
        cfg = ModelParserConfig(**config)
        policy = resolve_endpoint_policy(
            cfg.endpoint_policy,
            data_boundary=cfg.data_boundary,
            allow_external=cfg.allow_external,
        )
        if cfg.provider == "ollama":
            client = OllamaClient(
                model=cfg.model or "llama3.1",
                base_url=cfg.base_url or "http://localhost:11434",
                timeout=cfg.timeout_s,
                endpoint_policy=policy,
            )
        elif cfg.provider == "openai-compat":
            client = OpenAICompatClient(
                model=cfg.model or "local-model",
                base_url=cfg.base_url or "http://localhost:1234/v1",
                api_key=cfg.api_key or "local",
                timeout=cfg.timeout_s,
                endpoint_policy=policy,
            )
        else:
            raise ValueError(f"Unsupported provider: {cfg.provider}")
        return cls(client, cfg)

    def parse(self, path: str | Path) -> List[DocumentChunk]:
        if not self._config.allow_llm:
            raise ValueError(
                "ModelParser requires explicit opt-in. "
                "Set allow_llm=True in ModelParserConfig or parser config."
            )
        path_obj = Path(path)
        with self._tracer.span("ingest.parse", {"path": str(path_obj), "parser": "ModelParser"}):
            start = monotonic()
            text = path_obj.read_text(encoding="utf-8", errors="ignore")
            truncated = False
            if self._config.max_chars and len(text) > self._config.max_chars:
                text = text[: self._config.max_chars]
                truncated = True
            redaction_result = self._maybe_redact(text)
            payload = self._render_text(redaction_result.text)

            self._metrics.increment("kglib.ingest.model_parser.calls")
            if truncated:
                self._metrics.increment("kglib.ingest.model_parser.truncated")
            if redaction_result.redacted:
                self._metrics.increment(
                    "kglib.ingest.model_parser.redacted",
                    tags={"rules": ",".join(sorted(redaction_result.counts))},
                )

            try:
                output, validation, variants = self._chunk_text(payload)
            except Exception as exc:  # noqa: BLE001
                duration_ms = (monotonic() - start) * 1000.0
                self._metrics.increment(
                    "kglib.ingest.model_parser.failure",
                    tags={"error": type(exc).__name__},
                )
                self._metrics.record("kglib.ingest.model_parser.latency_ms", duration_ms)
                chunks = self._fallback_chunks(
                    path_obj,
                    text,
                    redaction_result,
                    reason=type(exc).__name__,
                    status="error",
                )
                self.last_stats = ModelParserStats(
                    path=str(path_obj),
                    success=False,
                    error=type(exc).__name__,
                    truncated=truncated,
                    redacted=redaction_result.redacted,
                    redaction_counts=redaction_result.counts,
                    chunk_count=len(chunks),
                    coverage=None,
                    latency_ms=duration_ms,
                    fallback_used=True,
                    consistency_runs=max(1, self._config.consistency_runs),
                    consistency_variants=0,
                    validation_errors=[],
                )
                return chunks

            self._metrics.record(
                "kglib.ingest.model_parser.consistency_variants", float(variants)
            )

            normalized_output, validation = self._normalize_output(output, validation, payload)
            if validation.valid is False and self._config.strict_validation:
                duration_ms = (monotonic() - start) * 1000.0
                self._metrics.increment(
                    "kglib.ingest.model_parser.invalid",
                    tags={"errors": ",".join(validation.errors)},
                )
                self._metrics.increment(
                    "kglib.ingest.model_parser.failure",
                    tags={"error": "validation"},
                )
                self._metrics.record("kglib.ingest.model_parser.latency_ms", duration_ms)
                chunks = self._fallback_chunks(
                    path_obj, text, redaction_result, reason="validation", status="fallback"
                )
                self.last_stats = ModelParserStats(
                    path=str(path_obj),
                    success=False,
                    error="validation",
                    truncated=truncated,
                    redacted=redaction_result.redacted,
                    redaction_counts=redaction_result.counts,
                    chunk_count=len(chunks),
                    coverage=validation.coverage,
                    latency_ms=duration_ms,
                    fallback_used=True,
                    consistency_runs=max(1, self._config.consistency_runs),
                    consistency_variants=variants,
                    validation_errors=validation.errors,
                )
                return chunks

            base = base_chunk_metadata(path_obj, parser=self.__class__.__name__)
            base["llm_provider"] = self._config.provider
            if self._config.model:
                base["llm_model"] = self._config.model
            base["llm_parse_status"] = "ok"
            base["llm_schema"] = "chunking_v1"
            base["llm_schema_hash"] = self._OUTPUT_SPEC.schema_hash()
            if truncated:
                base["truncated"] = True
            if redaction_result.redacted:
                base["redacted"] = True
                base["redaction_counts"] = dict(redaction_result.counts)

            chunks: List[DocumentChunk] = []
            raw_lines = text.splitlines()
            redacted_lines = redaction_result.text.splitlines() if redaction_result.redacted else raw_lines
            for idx, row in enumerate(normalized_output.chunks):
                chunk_id = f"{path_obj.stem}-{idx}"
                chunk_text = self._resolve_chunk_text(
                    row,
                    raw_lines,
                    redacted_lines,
                    text,
                    redaction_result,
                )
                metadata = merge_chunk_metadata(
                    base,
                    {
                        "chunk_id": chunk_id,
                        "heading": row.title,
                        "line_start": row.start_line,
                        "line_end": row.end_line,
                    },
                )
                chunks.append(DocumentChunk(id=chunk_id, text=chunk_text, metadata=metadata))

            duration_ms = (monotonic() - start) * 1000.0
            self._metrics.increment("kglib.ingest.model_parser.success")
            self._metrics.record("kglib.ingest.model_parser.latency_ms", duration_ms)
            self._metrics.record(
                "kglib.ingest.model_parser.chunk_coverage",
                validation.coverage,
            )
            self._metrics.record(
                "kglib.ingest.model_parser.chunk_count",
                float(validation.chunk_count),
            )

            self.last_stats = ModelParserStats(
                path=str(path_obj),
                success=True,
                error=None,
                truncated=truncated,
                redacted=redaction_result.redacted,
                redaction_counts=redaction_result.counts,
                chunk_count=len(chunks),
                coverage=validation.coverage,
                latency_ms=duration_ms,
                fallback_used=False,
                consistency_runs=max(1, self._config.consistency_runs),
                consistency_variants=variants,
                validation_errors=validation.errors,
            )
            return chunks

    def parse_many(
        self, paths: Iterable[str | Path], max_workers: int | None = None
    ) -> dict[str, List[DocumentChunk]]:
        results: dict[str, List[DocumentChunk]] = {}
        for path, chunks in self.iter_parse(paths, max_workers=max_workers):
            results[str(path)] = chunks
        return results

    def iter_parse(
        self, paths: Iterable[str | Path], max_workers: int | None = None
    ) -> Iterable[tuple[Path, List[DocumentChunk]]]:
        path_list = [Path(p) for p in paths]
        worker_count = max_workers or self._config.max_concurrency or 1
        if worker_count <= 1 or len(path_list) <= 1:
            for path in path_list:
                yield path, self.parse(path)
            return
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(self.parse, path): path for path in path_list}
            for future in as_completed(futures):
                path = futures[future]
                yield path, future.result()

    def _wrap_client(self, client: ChatClient) -> ChatClient:
        retry_cfg = RetryConfig(
            max_attempts=self._config.retry_max_attempts,
            backoff_base=self._config.retry_backoff_base,
            backoff_max=self._config.retry_backoff_max,
            jitter=self._config.retry_jitter,
        )
        breaker_cfg = None
        if self._config.circuit_breaker_failures > 0:
            breaker_cfg = CircuitBreakerConfig(
                failure_threshold=self._config.circuit_breaker_failures,
                recovery_seconds=self._config.circuit_breaker_reset_s,
                half_open_successes=self._config.circuit_breaker_half_open_successes,
            )
        return build_resilient_client(
            client,
            retry_config=retry_cfg,
            rate_limit_per_minute=self._config.rate_limit_per_minute,
            max_concurrency=self._config.max_concurrency,
            circuit_breaker_config=breaker_cfg,
            metrics=self._metrics,
            tracer=self._tracer,
            name="model_parser",
            enabled=self._config.use_resilience,
        )

    def _build_fallback_parser(self):
        if not self._config.fallback_parser:
            return None
        try:
            from kglib.ingest.parsers.registry import create_parser, resolve_parser_name

            parser_name = resolve_parser_name(self._config.fallback_parser)
            return create_parser(parser_name, self._config.fallback_parser_config)
        except Exception:
            return None

    def _fallback_chunks(
        self,
        path: Path,
        text: str,
        redaction_result: RedactionResult,
        reason: str,
        status: str,
    ) -> List[DocumentChunk]:
        if self._fallback_parser is not None:
            chunks = self._fallback_parser.parse(path)
        else:
            chunk_id = f"{path.stem}-0"
            metadata = merge_chunk_metadata(
                base_chunk_metadata(path, parser=self.__class__.__name__),
                {"chunk_id": chunk_id},
            )
            chunks = [DocumentChunk(id=chunk_id, text=text, metadata=metadata)]
        for chunk in chunks:
            if chunk.metadata is None:
                chunk.metadata = {}
            if redaction_result.redacted:
                chunk.text = self._redact_chunk_text(chunk.text).text
            chunk.metadata["llm_fallback"] = True
            chunk.metadata["llm_fallback_reason"] = reason
            chunk.metadata["llm_parse_status"] = status
            if redaction_result.redacted:
                chunk.metadata["redacted"] = True
                chunk.metadata["redaction_counts"] = dict(redaction_result.counts)
        return chunks

    def _render_text(self, text: str) -> str:
        if not self._config.include_line_numbers:
            return text
        lines = text.splitlines()
        return "\n".join(f"{idx + 1}| {line}" for idx, line in enumerate(lines))

    def _chunk_text(self, text: str) -> tuple[_ChunkOutput, _ValidationReport, int]:
        runs = max(1, self._config.consistency_runs)
        outputs: list[_ChunkOutput] = []
        errors: list[str] = []
        for _ in range(runs):
            try:
                outputs.append(self._chunk_text_once(text))
            except Exception as exc:  # noqa: BLE001
                errors.append(type(exc).__name__)
        if not outputs:
            raise ValueError(f"No successful LLM chunking runs: {','.join(errors)}")

        variants = len({self._output_fingerprint(output) for output in outputs})
        best_report = None
        best_output = outputs[0]
        for output in outputs:
            report = self._validate_output(output, text)
            if best_report is None or report.score > best_report.score:
                best_report = report
                best_output = output
        if best_report is None:
            best_report = self._validate_output(best_output, text)

        if variants > 1:
            self._metrics.increment(
                "kglib.ingest.model_parser.inconsistent",
                tags={"variants": str(variants)},
            )
        return best_output, best_report, variants

    def _chunk_text_once(self, text: str) -> _ChunkOutput:
        title_instruction = (
            "Include a concise title for each chunk."
            if self._config.include_titles
            else "Set title to null for every chunk."
        )
        line_instruction = (
            "Line numbers are prefixed as 'N| ' so you can set start_line/end_line."
            if self._config.include_line_numbers
            else "Do not invent line numbers."
        )
        system = self._config.system_prompt or self._OUTPUT_SPEC.system_prompt(
            "You split documents into coherent, self-contained chunks for retrieval. "
            f"{title_instruction} {line_instruction}"
        )
        user = (
            "Chunk the following document. "
            f"Return at most {self._config.max_chunks} chunks. "
            "If line numbers are included, populate start_line/end_line."
            "\n\nDocument:\n"
            f"{text}"
        )
        return self._runner.run(
            spec=self._OUTPUT_SPEC,
            client=self._client,
            system=system,
            user=user,
            required_hash=self._config.structured_schema_hash,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )

    def _normalize_output(
        self, output: _ChunkOutput, report: _ValidationReport, text: str
    ) -> tuple[_ChunkOutput, _ValidationReport]:
        if len(output.chunks) <= self._config.max_chunks:
            return output, report
        errors = list(report.errors)
        errors.append("max_chunks_exceeded")
        if self._config.strict_validation:
            return output, _ValidationReport(False, errors, report.coverage, report.chunk_count)
        trimmed = _ChunkOutput(chunks=output.chunks[: self._config.max_chunks])
        updated = self._validate_output(trimmed, text)
        merged = errors + [err for err in updated.errors if err not in errors]
        updated.errors = merged
        return trimmed, updated

    def _validate_output(self, output: _ChunkOutput, text: str) -> _ValidationReport:
        errors: list[str] = []
        if not output.chunks:
            errors.append("no_chunks")
        for row in output.chunks:
            if not row.text or not row.text.strip():
                errors.append("empty_chunk")
                break
            if self._config.include_line_numbers:
                if row.start_line is None or row.end_line is None:
                    errors.append("missing_line_numbers")
                    break
                if row.start_line > row.end_line:
                    errors.append("invalid_line_span")
                    break
        coverage = _chunk_coverage(text, output.chunks)
        if self._config.min_coverage is not None and coverage < self._config.min_coverage:
            errors.append("low_coverage")
        valid = not errors
        return _ValidationReport(valid=valid, errors=errors, coverage=coverage, chunk_count=len(output.chunks))

    def _output_fingerprint(self, output: _ChunkOutput) -> str:
        normalized = "||".join(_normalize_text(row.text) for row in output.chunks)
        return sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()

    def _maybe_redact(self, text: str) -> RedactionResult:
        if not self._config.redact:
            return RedactionResult(text=text, counts={})
        config = self._resolve_redaction_config()
        return redact_text(text, config)

    def _resolve_chunk_text(
        self,
        row: _ChunkRow,
        raw_lines: list[str],
        redacted_lines: list[str],
        fallback_text: str,
        redaction_result: RedactionResult,
    ) -> str:
        if (
            self._config.include_line_numbers
            and row.start_line is not None
            and row.end_line is not None
            and 1 <= row.start_line <= len(raw_lines)
        ):
            end_line = min(row.end_line, len(raw_lines))
            source_lines = redacted_lines if redaction_result.redacted else raw_lines
            return "\n".join(source_lines[row.start_line - 1 : end_line])
        if row.text:
            return self._strip_line_prefixes(row.text) if self._config.include_line_numbers else row.text
        return fallback_text

    def _resolve_redaction_config(self) -> RedactionConfig:
        config = self._config.redaction
        if isinstance(config, dict):
            cfg = RedactionConfig(**config)
            if not cfg.rules:
                cfg = RedactionConfig.default(cfg.replacement_template)
            return cfg
        if config is None:
            return RedactionConfig.default()
        return config

    def _redact_chunk_text(self, text: str) -> RedactionResult:
        if not self._config.redact:
            return RedactionResult(text=text, counts={})
        return redact_text(text, self._resolve_redaction_config())

    @staticmethod
    def _strip_line_prefixes(text: str) -> str:
        lines = text.splitlines()
        stripped: list[str] = []
        for line in lines:
            if "| " in line:
                head, tail = line.split("| ", 1)
                if head.strip().isdigit():
                    stripped.append(tail)
                    continue
            stripped.append(line)
        return "\n".join(stripped)

    def observability_info(self) -> dict[str, str]:
        info = {"llm_provider": self._config.provider}
        if self._config.model:
            info["llm_model"] = self._config.model
        return info


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def _chunk_coverage(text: str, chunks: list[_ChunkRow]) -> float:
    total = sum(len(chunk.text) for chunk in chunks if chunk.text)
    if not text:
        return 0.0
    return min(1.0, total / max(1, len(text)))
