from __future__ import annotations

from typing import Dict, List

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever
from kglib.retrieval.cache import CachedEmbedder, LRUCache, SubgraphCache
from kglib.retrieval.lexical import LexicalIndex
from kglib.store.base import GraphStore
from kglib.vector.base import Embedder, VectorStore


class HybridRetriever(Retriever):
    def __init__(
        self,
        graph_store: GraphStore,
        vector_store: VectorStore,
        embedder: Embedder,
        lexical_index: LexicalIndex | None = None,
        vector_weight: float = 0.7,
        lexical_weight: float = 0.3,
        depth: int = 1,
        embedding_cache: LRUCache[str, list[float]] | None = None,
        subgraph_cache: LRUCache[tuple[str, int, tuple[str, ...]], tuple[list[Node], list[Edge]]] | None = None,
        cache_namespace: str | None = None,
    ) -> None:
        self._graph_store = graph_store
        self._vector_store = vector_store
        if embedding_cache is not None:
            self._embedder = CachedEmbedder(embedder, cache=embedding_cache, namespace=cache_namespace)
        else:
            self._embedder = embedder
        self._lexical_index = lexical_index
        self._vector_weight = vector_weight
        self._lexical_weight = lexical_weight
        self._depth = depth
        self._subgraph_cache = (
            SubgraphCache(cache=subgraph_cache, namespace=cache_namespace) if subgraph_cache is not None else None
        )

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        vectors = self._embedder.embed([query])
        hits = self._vector_store.query(vectors[0], k=k)
        vector_scores = _extract_scores(hits)
        lexical_scores: Dict[str, float] = {}
        if self._lexical_index is not None:
            lexical_scores = {node_id: float(score) for node_id, score in self._lexical_index.search(query, k=k)}
        combined_scores = _combine_scores(
            vector_scores, lexical_scores, self._vector_weight, self._lexical_weight
        )
        if k and len(combined_scores) > k:
            combined_scores = dict(list(combined_scores.items())[:k])
        node_ids = list(combined_scores.keys())
        cache_meta: dict[str, object] = {}
        nodes: List[Node] = []
        edges: List[Edge] = []
        subgraph_hit = False

        if self._subgraph_cache is not None and node_ids:
            cached = self._subgraph_cache.get(node_ids, depth=self._depth)
            cache_meta["subgraph"] = self._subgraph_cache.last_stats()
            if cached is not None:
                nodes, edges = cached
                subgraph_hit = True

        if not subgraph_hit and node_ids:
            graph_items = self._graph_store.subgraph(node_ids, depth=self._depth)
            nodes = [item for item in graph_items if isinstance(item, Node)]
            edges = [item for item in graph_items if isinstance(item, Edge)]
            if self._subgraph_cache is not None:
                self._subgraph_cache.set(node_ids, depth=self._depth, nodes=nodes, edges=edges)

        embed_stats = getattr(self._embedder, "last_stats", None)
        if callable(embed_stats):
            cache_meta["embedding"] = embed_stats()
        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata={
                "scores": combined_scores,
                "vector_scores": vector_scores,
                "lexical_scores": lexical_scores,
                "strategy": "hybrid",
                **({"cache": cache_meta} if cache_meta else {}),
            },
        )


def _extract_scores(hits: list[dict]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for hit in hits:
        payload = hit.get("payload") or {}
        node_id = payload.get("node_id") or payload.get("id") or hit.get("id")
        if node_id is None:
            continue
        score = float(hit.get("score", 0.0))
        existing = scores.get(str(node_id))
        if existing is None or score > existing:
            scores[str(node_id)] = score
    return scores


def _normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    min_score = min(values)
    max_score = max(values)
    if max_score == min_score:
        return {key: 1.0 for key in scores}
    span = max_score - min_score
    return {key: (value - min_score) / span for key, value in scores.items()}


def _combine_scores(
    vector_scores: Dict[str, float],
    lexical_scores: Dict[str, float],
    vector_weight: float,
    lexical_weight: float,
) -> Dict[str, float]:
    if not lexical_scores:
        return dict(sorted(vector_scores.items(), key=lambda item: item[1], reverse=True))
    if not vector_scores:
        return dict(sorted(lexical_scores.items(), key=lambda item: item[1], reverse=True))

    vec_norm = _normalize_scores(vector_scores)
    lex_norm = _normalize_scores(lexical_scores)
    vec_w = max(vector_weight, 0.0)
    lex_w = max(lexical_weight, 0.0)
    total = vec_w + lex_w
    if total == 0:
        vec_w = 0.5
        lex_w = 0.5
        total = 1.0
    vec_w /= total
    lex_w /= total

    combined: Dict[str, float] = {}
    for node_id in set(vec_norm) | set(lex_norm):
        combined[node_id] = vec_w * vec_norm.get(node_id, 0.0) + lex_w * lex_norm.get(node_id, 0.0)
    return dict(sorted(combined.items(), key=lambda item: item[1], reverse=True))
