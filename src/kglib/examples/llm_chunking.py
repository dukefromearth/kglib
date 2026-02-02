from __future__ import annotations

from pathlib import Path

from kglib.ingest.pipeline import IngestPipeline
from kglib.ingest.parsers.model_parser import ModelParser
from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.store.memory_store import InMemoryGraphStore


def main() -> None:
    # Example: LLM-backed chunking + relation extraction.
    # Requires a local OpenAI-compatible server (e.g., LM Studio).
    parser = ModelParser.from_config(
        {
            "provider": "openai-compat",
            "model": "mistralai/ministral-3-14b-reasoning",
            "base_url": "http://localhost:1234/v1",
            "allow_llm": True,
            "redact": True,
            "include_line_numbers": False,
            "max_chunks": 32,
            "structured_schema_hash": "bec681176c1c7d5296333dd72ed93e5ce12849a11488fc8a70982e88b2a60c3c",
        }
    )
    extractor = LLMRelationExtractor(
        provider="openai-compat",
        model="mistralai/ministral-3-14b-reasoning",
        base_url="http://localhost:1234/v1",
        structured_schema_hash="2292010c8de9529b41047df63b97cdf5cdabaf70393282fef3a1ed96a643b2fc",
    )
    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(
        parser,
        extractor,
        linker,
        store,
        include_chunk_nodes=True,
    )

    source = Path("src/kglib/examples/data/incident/incident_report.txt")
    nodes, edges = pipeline.ingest_path(source)
    print(f"nodes={len(nodes)} edges={len(edges)}")


if __name__ == "__main__":
    main()
