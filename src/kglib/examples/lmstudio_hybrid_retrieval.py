from __future__ import annotations

from pathlib import Path
from typing import List

import math
from typing import Tuple

import numpy as np

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult, Node
from kglib.ingest.extractors import CombinedExtractor, LLMRelationExtractor, SpacyNERExtractor
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.pipeline import IngestPipeline
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.store.memory_store import InMemoryGraphStore
from kglib.vector import OpenAICompatEmbedder


class SimpleParser:
    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text()
        return [DocumentChunk(id=Path(path).stem, text=text, metadata={"source_id": str(path)})]


class FallbackExtractor:
    def extract(self, chunks: List[DocumentChunk]) -> ExtractionResult:
        # Simple capitalized token extractor if spaCy model isn't installed.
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
    # LM Studio (OpenAI-compatible) must be running at http://localhost:1234
    embed_model = "text-embedding-nomic-embed-text-v1.5"
    chat_model = "mistralai/ministral-3-14b-reasoning"
    base_url = "http://localhost:1234/v1"

    # Connectivity check
    try:
        import requests  # type: ignore

        resp = requests.post(
            f"{base_url}/embeddings",
            json={"model": embed_model, "input": "ping"},
            timeout=5,
        )
        resp.raise_for_status()
    except Exception as exc:
        print(f"LM Studio not reachable at {base_url}: {exc}")
        return

    parser = SimpleParser()

    llm_extractor = LLMRelationExtractor(provider="openai-compat", model=chat_model, base_url=base_url)
    try:
        ner_extractor = SpacyNERExtractor()
        extractor = CombinedExtractor([ner_extractor, llm_extractor])
    except Exception:
        extractor = CombinedExtractor([llm_extractor, FallbackExtractor()])

    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()

    pipeline = IngestPipeline(parser, extractor, linker, store)
    sample = Path(__file__).parent / "sample.txt"
    pipeline.ingest_path(sample)

    embedder = OpenAICompatEmbedder(model=embed_model, base_url=base_url)

    # Build simple in-memory vector index (brute force)
    nodes = store.search_nodes("", k=1000)
    node_ids, node_vectors = _embed_nodes(nodes, embedder)

    def vector_search(query: str, k: int = 5) -> list[str]:
        q_vec = np.array(embedder.embed([query])[0], dtype=np.float32)
        sims = np.dot(node_vectors, q_vec) / (np.linalg.norm(node_vectors, axis=1) * np.linalg.norm(q_vec) + 1e-9)
        top_idx = np.argsort(-sims)[:k]
        return [node_ids[i] for i in top_idx if sims[i] > 0]

    hit_ids = vector_search("Alice", k=5)
    graph_items = store.subgraph(hit_ids, depth=1) if hit_ids else []
    nodes = [item for item in graph_items if isinstance(item, Node)]

    retriever = SimpleGraphRetriever(store)
    hybrid_nodes = [n.id for n in nodes] + [n.id for n in retriever.retrieve("Alice", k=5).nodes]
    print("Nodes:", hybrid_nodes)


def _embed_nodes(nodes, embedder) -> Tuple[list[str], np.ndarray]:
    texts = []
    ids = []
    for node in nodes:
        name = node.properties.get("name") or node.id
        texts.append(str(name))
        ids.append(node.id)
    vectors = np.array(embedder.embed(texts), dtype=np.float32)
    return ids, vectors


if __name__ == "__main__":
    main()
