from pathlib import Path

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult
from kglib.ingest.pipeline import IngestPipeline
from kglib.store.memory_store import InMemoryGraphStore


class DummyParser:
    def parse(self, path: str | Path):
        return [
            DocumentChunk(
                id="chunk-1",
                text="Alpha depends on Beta.",
                metadata={
                    "source_id": str(path),
                    "line_start": 1,
                    "line_end": 1,
                },
            )
        ]


class EmptyExtractor:
    def extract(self, chunks):
        return ExtractionResult()


class EntityExtractor:
    def extract(self, chunks):
        return ExtractionResult(
            entities=[
                EntityMention(
                    text="Alpha",
                    label="Entity",
                    metadata={"chunk_id": chunks[0].id, "source_id": chunks[0].metadata.get("source_id")},
                )
            ],
            relations=[],
        )


class PassthroughLinker:
    def link(self, entities):
        return entities


def test_ingest_pipeline_emits_chunk_nodes(tmp_path: Path):
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=EmptyExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        include_chunk_nodes=True,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    assert edges == []
    assert len(nodes) == 1
    node = nodes[0]
    assert node.type == "DocumentChunk"
    assert node.properties.get("text") == "Alpha depends on Beta."
    assert node.provenance is not None
    assert node.provenance.source_id == str(source)


def test_ingest_pipeline_links_chunk_mentions(tmp_path: Path):
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser=DummyParser(),
        extractor=EntityExtractor(),
        linker=PassthroughLinker(),
        graph_store=store,
        include_chunk_nodes=True,
    )
    source = tmp_path / "input.txt"
    source.write_text("Alpha depends on Beta.")
    nodes, edges = pipeline.ingest_path(source)

    assert len(nodes) == 2
    assert len(edges) == 1
    edge = edges[0]
    assert edge.type == "MENTIONS"
