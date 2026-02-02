import json
from pathlib import Path

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult, RelationMention
from kglib.ingest.pipeline import IngestPipeline
from kglib.observability import (
    IngestTelemetry,
    StructuredEventLogger,
    format_schema_health,
    summarize_telemetry,
)
from kglib.observability.ingest import infer_schema_issues
from kglib.store.memory_store import InMemoryGraphStore


class DummyParser:
    def parse(self, path: str | Path):
        return [DocumentChunk(id="chunk-1", text="Alpha", metadata={"source_id": str(path)})]


class DummyExtractor:
    def extract(self, chunks):
        return ExtractionResult(
            entities=[
                EntityMention(
                    text="Alpha",
                    label="Entity",
                    metadata={"chunk_id": chunks[0].id, "source_id": chunks[0].metadata.get("source_id")},
                )
            ],
            relations=[
                RelationMention(
                    src_text="Alpha",
                    dst_text="Alpha",
                    relation="REFERS_TO",
                    metadata={"chunk_id": chunks[0].id, "source_id": chunks[0].metadata.get("source_id")},
                )
            ],
        )


class PassthroughLinker:
    def link(self, entities):
        return entities


def test_ingest_telemetry_records_parse_and_logs(tmp_path: Path):
    log_path = tmp_path / "ingest.jsonl"
    logger = StructuredEventLogger(log_path)
    telemetry = IngestTelemetry(logger=logger)

    telemetry.record_parse(
        path="doc.txt",
        parser="ModelParser",
        status="ok",
        duration_ms=12.5,
        chunk_count=2,
        truncated=True,
        llm_provider="openai-compat",
        llm_model="dummy-model",
        trace_id="trace-1",
    )

    snapshot = telemetry.snapshot()
    overall = snapshot["overall"]
    assert overall["files_total"] == 1
    assert overall["files_success"] == 1
    assert overall["success_rate"] == 1.0
    assert overall["chunks_total"] == 2
    assert overall["truncated_files"] == 1
    assert overall["avg_duration_ms"] == 12.5

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "parse_complete"
    assert payload["details"]["parser"] == "ModelParser"
    assert payload["details"]["llm_model"] == "dummy-model"
    assert payload["details"]["trace_id"] == "trace-1"


def test_ingest_pipeline_propagates_trace_id(tmp_path: Path):
    source = tmp_path / "doc.txt"
    source.write_text("Alpha", encoding="utf-8")

    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=DummyExtractor(),
        linker=PassthroughLinker(),
        graph_store=InMemoryGraphStore(),
    )

    nodes, edges = pipeline.ingest_path(source, trace_id="trace-xyz")

    assert nodes
    assert edges
    assert all(node.provenance and node.provenance.trace_id == "trace-xyz" for node in nodes)
    assert all(edge.provenance and edge.provenance.trace_id == "trace-xyz" for edge in edges)


def test_ingest_telemetry_schema_mismatch_counts(tmp_path: Path):
    class _SchemaParser:
        def parse(self, path: str | Path):
            return [
                DocumentChunk(
                    id="chunk-1",
                    text="Alpha",
                    metadata={
                        "source_id": str(path),
                        "llm_schema": "chunking_v1",
                        "llm_schema_hash": "bad",
                    },
                )
            ]

    store = InMemoryGraphStore()
    telemetry_log = tmp_path / "telemetry.jsonl"
    telemetry = IngestTelemetry(StructuredEventLogger(telemetry_log))
    pipeline = IngestPipeline(
        parser=_SchemaParser(),
        extractor=DummyExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        telemetry=telemetry,
    )
    source = tmp_path / "doc.txt"
    source.write_text("Alpha")
    pipeline.ingest_path(source)

    lines = telemetry_log.read_text().strip().splitlines()
    payload = json.loads(lines[-1])
    details = payload["details"]
    assert details["llm_schema_mismatch"] == 1


def test_infer_schema_issues_counts():
    chunks = [
        DocumentChunk(
            id="c1",
            text="Alpha",
            metadata={"llm_schema": "chunking_v1", "llm_schema_hash": "bad"},
        )
    ]
    mismatch, missing, unknown = infer_schema_issues(chunks)
    assert mismatch == 1
    assert missing == 0
    assert unknown == 0


def test_summarize_telemetry():
    snapshot = {
        "overall": {"llm_schema_mismatch": 2, "llm_schema_missing": 1, "llm_schema_unknown": 0}
    }
    summary = summarize_telemetry(snapshot)
    assert summary == {
        "llm_schema_mismatch": 2,
        "llm_schema_missing": 1,
        "llm_schema_unknown": 0,
    }


def test_format_schema_health():
    summary = {"llm_schema_mismatch": 0, "llm_schema_missing": 1, "llm_schema_unknown": 0}
    assert format_schema_health(summary) == "schema_health=warn mismatch=0 missing=1 unknown=0"
