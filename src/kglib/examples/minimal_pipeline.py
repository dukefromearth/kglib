from __future__ import annotations

from pathlib import Path
from typing import List

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.pipeline import IngestPipeline
from kglib.store.memory_store import InMemoryGraphStore


class SimpleParser:
    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text()
        return [DocumentChunk(id=Path(path).stem, text=text, metadata={"source_id": str(path)})]


class CapitalizedEntityExtractor:
    def extract(self, chunks: List[DocumentChunk]) -> ExtractionResult:
        entities: List[EntityMention] = []
        for chunk in chunks:
            for token in chunk.text.split():
                if token.istitle() and len(token) > 2:
                    entities.append(
                        EntityMention(
                            text=token.strip(",."),
                            label="Entity",
                            metadata={"chunk_id": chunk.id, "source_id": chunk.metadata.get("source_id")},
                        )
                    )
        return ExtractionResult(entities=entities, relations=[])


def main() -> None:
    parser = SimpleParser()
    extractor = CapitalizedEntityExtractor()
    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(parser, extractor, linker, store)

    sample = Path(__file__).parent / "sample.txt"
    pipeline.ingest_path(sample)

    graph = store.dump()
    print(graph)


if __name__ == "__main__":
    main()
