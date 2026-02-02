from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult, Node
from kglib.ingest.extractors import CombinedExtractor, SpacyNERExtractor
from kglib.ingest.extractors.llm_extractor import LLMRelationExtractor
from kglib.ingest.linker.simple_linker import SimpleFuzzyLinker
from kglib.ingest.pipeline import IngestPipeline
from kglib.retrieval.simple_retriever import SimpleGraphRetriever
from kglib.store.memory_store import InMemoryGraphStore
from kglib.vector import OpenAICompatEmbedder

DATA_PATH = Path(__file__).parent / "data" / "space" / "space_brief.txt"

# Domain-specific rule-based relation hints for high-signal edges
KEY_RELATIONS = {
    "Gateway": "PARTNERS_WITH",
    "Artemis": "PART_OF",
    "ISS": "PARTNERS_WITH",
    "Starship": "BUILDS",
    "Falcon Heavy": "SUPPORTS",
}


class SimpleParser:
    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text()
        return [DocumentChunk(id=Path(path).stem, text=text, metadata={"source_id": str(path)})]


def domain_relation_seed(chunks: List[DocumentChunk]) -> ExtractionResult:
    entities: List[EntityMention] = []
    relations = []
    for chunk in chunks:
        lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
        for line in lines:
            tokens = line.split()
            capitalized = [t.strip(",.()") for t in tokens if t[:1].isupper()]
            for token in capitalized:
                entities.append(
                    EntityMention(
                        text=token,
                        label="Entity",
                        metadata={"chunk_id": chunk.id, "source_id": chunk.metadata.get("source_id")},
                    )
                )
        # simple pattern: "X is ... program" -> edge X PART_OF Artemis
        if "Artemis" in line:
            for word in ["Gateway", "Orion", "SLS"]:
                if word in line:
                    relations.append(
                        Relation(word, "PART_OF", "Artemis", chunk.metadata.get("source_id"), chunk.id)
                    )
        if "Gateway partners" in line:
            partners = ["NASA", "ESA", "JAXA", "CSA"]
            for p in partners:
                relations.append(Relation(p, "PARTNERS_WITH", "Gateway", chunk.metadata.get("source_id"), chunk.id))
    return ExtractionResult(entities=entities, relations=relations)


class Relation:
    def __init__(self, src: str, rel: str, dst: str, source_id: str, chunk_id: str):
        self.src_text = src
        self.dst_text = dst
        self.relation = rel
        self.metadata = {"chunk_id": chunk_id, "source_id": source_id}


class RelationExtractorWrapper:
    """Wrap rule-based hints with optional LM Studio relation extraction."""

    def __init__(self, llm=False, base_url="http://localhost:1234/v1", model="mistralai/ministral-3-14b-reasoning"):
        self._llm = llm
        self._base_url = base_url
        self._model = model
        self._llm_extractor = None
        if llm:
            try:
                self._llm_extractor = LLMRelationExtractor(
                    provider="openai-compat", model=model, base_url=base_url
                )
            except Exception:
                self._llm = False

    def extract(self, chunks: List[DocumentChunk]) -> ExtractionResult:
        base = domain_relation_seed(chunks)
        if not self._llm_extractor:
            return base
        llm_result = self._llm_extractor.extract(chunks)
        base.entities.extend(llm_result.entities)
        base.relations.extend(llm_result.relations)
        return base


def build_graph(use_lmstudio: bool = False):
    parser = SimpleParser()
    chunks = parser.parse(DATA_PATH)

    # Entity extraction
    try:
        ner = SpacyNERExtractor()
    except Exception:
        ner = None

    rel = RelationExtractorWrapper(llm=use_lmstudio)
    extractors = [rel]
    if ner:
        extractors.insert(0, ner)
    extractor = CombinedExtractor(extractors)
    linker = SimpleFuzzyLinker()
    store = InMemoryGraphStore()
    pipeline = IngestPipeline(parser, extractor, linker, store)
    pipeline.ingest_path(DATA_PATH)
    return store


def hybrid_search(store: InMemoryGraphStore, query: str, base_url: str = "http://localhost:1234/v1"):
    embedder = OpenAICompatEmbedder(model="text-embedding-nomic-embed-text-v1.5", base_url=base_url)
    nodes = store.search_nodes("", k=1000)
    texts = [(node.properties.get("name") or node.id) for node in nodes]
    vectors = np.array(embedder.embed(texts), dtype=np.float32)
    q_vec = np.array(embedder.embed([query])[0], dtype=np.float32)
    sims = np.dot(vectors, q_vec) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_vec) + 1e-9)
    top_idx = np.argsort(-sims)[:5]
    hit_ids = [nodes[i].id for i in top_idx if sims[i] > 0]
    graph_items = store.subgraph(hit_ids, depth=1) if hit_ids else []
    nodes_found = [item for item in graph_items if isinstance(item, Node)]
    edges_found = [item for item in graph_items if not isinstance(item, Node)]
    return nodes_found, edges_found


def main() -> None:
    store = build_graph(use_lmstudio=False)

    # Simple retrieval
    retriever = SimpleGraphRetriever(store)
    result = retriever.retrieve("Gateway", k=5)
    print("--- Graph retrieval: Gateway ---")
    for node in result.nodes:
        src = node.provenance.source_id if node.provenance else ""
        print(node.id, node.type, node.properties.get("name"), "source:", src)

    # Hybrid semantic search (requires LM Studio embeddings)
    try:
        nodes_found, edges_found = hybrid_search(store, "Who partners on Gateway?")
        print("\n--- Hybrid search: Gateway partners ---")
        for node in nodes_found:
            src = node.provenance.source_id if node.provenance else ""
            print(node.id, node.properties.get("name"), "source:", src)
        for edge in edges_found:
            print(edge.id, edge.type, edge.src, edge.dst)
    except Exception as exc:
        print(f"Hybrid search skipped (need LM Studio embeddings running): {exc}")

    # Another retrieval example
    result2 = retriever.retrieve("Artemis", k=5)
    print("\n--- Graph retrieval: Artemis ---")
    for node in result2.nodes:
        src = node.provenance.source_id if node.provenance else ""
        print(node.id, node.properties.get("name"), "source:", src)


if __name__ == "__main__":
    main()
