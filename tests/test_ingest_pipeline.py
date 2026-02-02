from pathlib import Path

from kglib.core.models import DocumentChunk, ExtractionResult, RelationMention
from kglib.ingest.pipeline import IngestPipeline
from kglib.store.memory_store import InMemoryGraphStore


class DummyParser:
    def parse(self, path: str | Path):
        return [
            DocumentChunk(
                id="chunk-1",
                text="Alpha depends on Beta.",
                metadata={"source_id": str(path)},
            )
        ]


class RelationsOnlyExtractor:
    def extract(self, chunks):
        return ExtractionResult(
            entities=[],
            relations=[
                RelationMention(
                    src_text="Alpha",
                    dst_text="Beta",
                    relation="DEPENDS_ON",
                    metadata={"chunk_id": chunks[0].id, "source_id": chunks[0].metadata.get("source_id")},
                )
            ],
        )


class PassthroughLinker:
    def link(self, entities):
        return entities


def test_ingest_pipeline_synthesizes_entities_from_relations(tmp_path: Path):
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=RelationsOnlyExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        synthesize_entities=True,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    assert len(nodes) == 2
    assert len(edges) == 1
    assert {node.properties.get("name") for node in nodes} == {"Alpha", "Beta"}


def test_ingest_pipeline_without_synthesis_drops_relations(tmp_path: Path):
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=RelationsOnlyExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        synthesize_entities=False,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    assert nodes == []
    assert edges == []


def test_ingest_pipeline_propagates_schema_metadata(tmp_path: Path):
    class _SchemaExtractor:
        def extract(self, chunks):
            return ExtractionResult(
                entities=[],
                relations=[
                    RelationMention(
                        src_text="Alpha",
                        dst_text="Beta",
                        relation="relates",
                        metadata={
                            "chunk_id": chunks[0].id,
                            "source_id": chunks[0].metadata.get("source_id"),
                            "schema": "relation_extraction_v1",
                            "schema_hash": "deadbeef",
                        },
                    )
                ],
            )

    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=_SchemaExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        synthesize_entities=True,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    edge = edges[0]
    assert edge.properties.get("llm_schema") == "relation_extraction_v1"
    assert edge.properties.get("llm_schema_hash") == "deadbeef"


def test_ingest_pipeline_propagates_chunk_schema_metadata(tmp_path: Path):
    class _SchemaParser:
        def parse(self, path: str | Path):
            return [
                DocumentChunk(
                    id="chunk-1",
                    text="Alpha depends on Beta.",
                    metadata={
                        "source_id": str(path),
                        "llm_schema": "chunking_v1",
                        "llm_schema_hash": "beefcafe",
                    },
                )
            ]

    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=_SchemaParser(),
        extractor=RelationsOnlyExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        synthesize_entities=True,
        include_chunk_nodes=True,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    chunk_node = next(node for node in nodes if node.type == "DocumentChunk")
    assert chunk_node.properties.get("llm_schema") == "chunking_v1"
    assert chunk_node.properties.get("llm_schema_hash") == "beefcafe"
