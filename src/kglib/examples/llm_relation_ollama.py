from __future__ import annotations

from pathlib import Path

from kglib.ingest.extractors import CombinedExtractor, LLMRelationExtractor, SpacyNERExtractor
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.parsers.unstructured_parser import UnstructuredParser
from kglib.ingest.pipeline import IngestPipeline
from kglib.store.memory_store import InMemoryGraphStore


def main() -> None:
    # Requires Ollama running locally: http://localhost:11434
    # Example: ollama run llama3.1
    parser = UnstructuredParser()
    extractor = CombinedExtractor(
        [
            SpacyNERExtractor(),
            LLMRelationExtractor(provider="ollama", model="llama3.1"),
        ]
    )
    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()

    pipeline = IngestPipeline(parser, extractor, linker, store)
    sample = Path(__file__).parent / "sample.txt"
    pipeline.ingest_path(sample)

    print(store.dump())


if __name__ == "__main__":
    main()
