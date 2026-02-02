from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from kglib.llm.structured import registered_specs


def generate_trace_id() -> str:
    return uuid4().hex


@dataclass
class ParseMetrics:
    files_total: int = 0
    files_success: int = 0
    files_failed: int = 0
    chunks_total: int = 0
    truncated_files: int = 0
    duration_ms_total: float = 0.0
    max_duration_ms: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)
    llm_schema_mismatch: int = 0
    llm_schema_missing: int = 0
    llm_schema_unknown: int = 0

    def record(
        self,
        *,
        status: str,
        duration_ms: float,
        chunk_count: int,
        truncated: bool,
        llm_schema_mismatch: int = 0,
        llm_schema_missing: int = 0,
        llm_schema_unknown: int = 0,
        success: bool | None = None,
    ) -> None:
        self.files_total += 1
        if success is None:
            success = status == "ok"
        if success:
            self.files_success += 1
        else:
            self.files_failed += 1
        self.chunks_total += max(chunk_count, 0)
        if truncated:
            self.truncated_files += 1
        self.duration_ms_total += max(duration_ms, 0.0)
        if duration_ms > self.max_duration_ms:
            self.max_duration_ms = duration_ms
        self.status_counts[status] = self.status_counts.get(status, 0) + 1
        self.llm_schema_mismatch += max(llm_schema_mismatch, 0)
        self.llm_schema_missing += max(llm_schema_missing, 0)
        self.llm_schema_unknown += max(llm_schema_unknown, 0)

    def snapshot(self) -> dict[str, Any]:
        success_rate = None
        avg_duration = None
        avg_chunks = None
        if self.files_total:
            success_rate = self.files_success / self.files_total
            avg_duration = self.duration_ms_total / self.files_total
            avg_chunks = self.chunks_total / self.files_total
        return {
            "files_total": self.files_total,
            "files_success": self.files_success,
            "files_failed": self.files_failed,
            "success_rate": success_rate,
            "chunks_total": self.chunks_total,
            "avg_chunks_per_file": avg_chunks,
            "truncated_files": self.truncated_files,
            "duration_ms_total": self.duration_ms_total,
            "avg_duration_ms": avg_duration,
            "max_duration_ms": self.max_duration_ms,
            "status_counts": dict(self.status_counts),
            "llm_schema_mismatch": self.llm_schema_mismatch,
            "llm_schema_missing": self.llm_schema_missing,
            "llm_schema_unknown": self.llm_schema_unknown,
        }


class StructuredEventLogger:
    def __init__(self, path: Path, enabled: bool = True, max_payload_chars: int = 4000) -> None:
        self._path = Path(path)
        self._enabled = enabled
        self._max_payload_chars = max_payload_chars

    def log(self, event: str, details: dict[str, Any] | None = None) -> None:
        if not self._enabled:
            return
        payload = details or {}
        record = {
            "timestamp": _now_iso(),
            "event": event,
            "details": _truncate_payload(payload, self._max_payload_chars),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


class NullEventLogger(StructuredEventLogger):
    def __init__(self) -> None:
        super().__init__(Path("/dev/null"), enabled=False)


class IngestTelemetry:
    def __init__(self, logger: StructuredEventLogger | None = None, enabled: bool = True) -> None:
        self._enabled = enabled
        self._logger = logger or NullEventLogger()
        self._metrics = ParseMetrics()
        self._by_parser: dict[str, ParseMetrics] = {}

    def record_parse(
        self,
        *,
        path: str,
        parser: str,
        status: str,
        duration_ms: float,
        chunk_count: int,
        truncated: bool,
        llm_schema_mismatch: int = 0,
        llm_schema_missing: int = 0,
        llm_schema_unknown: int = 0,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        trace_id: str | None = None,
        success: bool | None = None,
        error: str | None = None,
    ) -> None:
        if not self._enabled:
            return
        self._metrics.record(
            status=status,
            duration_ms=duration_ms,
            chunk_count=chunk_count,
            truncated=truncated,
            success=success,
            llm_schema_mismatch=llm_schema_mismatch,
            llm_schema_missing=llm_schema_missing,
            llm_schema_unknown=llm_schema_unknown,
        )
        key = _parser_key(parser, llm_provider=llm_provider, llm_model=llm_model)
        self._by_parser.setdefault(key, ParseMetrics()).record(
            status=status,
            duration_ms=duration_ms,
            chunk_count=chunk_count,
            truncated=truncated,
            success=success,
            llm_schema_mismatch=llm_schema_mismatch,
            llm_schema_missing=llm_schema_missing,
            llm_schema_unknown=llm_schema_unknown,
        )
        event = "parse_complete" if (success is None and status == "ok") or success else "parse_error"
        details = {
            "path": path,
            "parser": parser,
            "status": status,
            "duration_ms": duration_ms,
            "chunk_count": chunk_count,
            "truncated": truncated,
        }
        if llm_schema_mismatch or llm_schema_missing or llm_schema_unknown:
            details["llm_schema_mismatch"] = llm_schema_mismatch
            details["llm_schema_missing"] = llm_schema_missing
            details["llm_schema_unknown"] = llm_schema_unknown
        if llm_provider:
            details["llm_provider"] = llm_provider
        if llm_model:
            details["llm_model"] = llm_model
        if trace_id:
            details["trace_id"] = trace_id
        if error:
            details["error"] = error
        self._logger.log(event, details)

    def snapshot(self) -> dict[str, Any]:
        return {
            "overall": self._metrics.snapshot(),
            "by_parser": {key: metrics.snapshot() for key, metrics in self._by_parser.items()},
        }


def summarize_telemetry(snapshot: dict[str, Any]) -> dict[str, int]:
    overall = snapshot.get("overall", {}) if isinstance(snapshot, dict) else {}
    return {
        "llm_schema_mismatch": int(overall.get("llm_schema_mismatch") or 0),
        "llm_schema_missing": int(overall.get("llm_schema_missing") or 0),
        "llm_schema_unknown": int(overall.get("llm_schema_unknown") or 0),
    }


def format_schema_health(summary: dict[str, int]) -> str:
    mismatch = summary.get("llm_schema_mismatch", 0)
    missing = summary.get("llm_schema_missing", 0)
    unknown = summary.get("llm_schema_unknown", 0)
    status = "ok" if (mismatch + missing + unknown) == 0 else "warn"
    return (
        f"schema_health={status} "
        f"mismatch={mismatch} missing={missing} unknown={unknown}"
    )


def infer_schema_issues(chunks: list[object]) -> tuple[int, int, int]:
    from kglib.ingest.parsers import model_parser as _model_parser  # noqa: F401
    from kglib.ingest.extractors import llm_extractor as _llm_extractor  # noqa: F401

    specs = registered_specs()
    expected = {name: spec.schema_hash() for name, spec in specs.items()}
    mismatch = 0
    missing = 0
    unknown = 0
    for chunk in chunks:
        metadata = getattr(chunk, "metadata", {}) or {}
        schema_name = metadata.get("llm_schema") or metadata.get("schema")
        schema_hash = metadata.get("llm_schema_hash") or metadata.get("schema_hash")
        if not schema_name:
            continue
        expected_hash = expected.get(str(schema_name))
        if expected_hash is None:
            unknown += 1
            continue
        if not schema_hash:
            missing += 1
            continue
        if str(schema_hash) != expected_hash:
            mismatch += 1
    return mismatch, missing, unknown


def _parser_key(parser: str, llm_provider: str | None = None, llm_model: str | None = None) -> str:
    if llm_provider or llm_model:
        suffix = "/".join(part for part in (llm_provider, llm_model) if part)
        return f"{parser}:{suffix}"
    return parser


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_payload(payload: dict[str, Any], max_chars: int) -> dict[str, Any]:
    if max_chars <= 0:
        return {}
    try:
        text = json.dumps(payload, ensure_ascii=True)
    except Exception:
        return {"payload": "<unserializable>"}
    if len(text) <= max_chars:
        return payload
    truncated = text[:max_chars]
    return {"payload": truncated, "truncated": True}


def infer_parse_status(chunks: list[object]) -> str:
    if not chunks:
        return "empty"
    first = getattr(chunks[0], "metadata", {}) or {}
    status = first.get("llm_parse_status")
    if status:
        return str(status)
    return "ok"


def infer_truncated(chunks: list[object]) -> bool:
    for chunk in chunks:
        metadata = getattr(chunk, "metadata", {}) or {}
        if metadata.get("truncated"):
            return True
    return False


def infer_parser_info(parser: object, chunks: list[object]) -> dict[str, str]:
    info: dict[str, str] = {"parser": parser.__class__.__name__}
    provider = None
    model = None
    obs_info = getattr(parser, "observability_info", None)
    if callable(obs_info):
        extra = obs_info()
        if isinstance(extra, dict):
            provider = extra.get("llm_provider") or provider
            model = extra.get("llm_model") or model
    if chunks:
        metadata = getattr(chunks[0], "metadata", {}) or {}
        provider = metadata.get("llm_provider") or provider
        model = metadata.get("llm_model") or model
    if provider:
        info["llm_provider"] = str(provider)
    if model:
        info["llm_model"] = str(model)
    return info
