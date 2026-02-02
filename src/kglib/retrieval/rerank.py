from __future__ import annotations

from typing import Iterable, List, Sequence

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever
from kglib.vector.base import Embedder
from kglib.vector.rerank import SimpleCosineReranker


DEFAULT_TEXT_FIELDS = (
    "name",
    "title",
    "description",
    "doc",
    "text",
    "snippet",
    "qualname",
    "path",
    "signature",
)


class RerankingRetriever(Retriever):
    def __init__(
        self,
        base: Retriever,
        embedder: Embedder,
        text_fields: Sequence[str] | None = None,
        min_score: float | None = None,
        max_candidates: int | None = None,
        edge_policy: str = "both_in",
    ) -> None:
        self._base = base
        self._embedder = embedder
        self._text_fields = text_fields or DEFAULT_TEXT_FIELDS
        self._min_score = min_score
        self._max_candidates = max_candidates
        self._edge_policy = edge_policy
        self._reranker = SimpleCosineReranker(self._embedder.embed)

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        base_k = self._max_candidates or max(k, 20)
        base_result = self._base.retrieve(query, k=base_k, strategy=strategy)
        if not base_result.nodes:
            return base_result

        candidates = []
        for node in base_result.nodes:
            text = _node_text(node, self._text_fields)
            candidates.append((node.id, text))

        ranked = self._reranker.rerank(query, candidates)
        if self._min_score is not None:
            ranked = [item for item in ranked if item[1] >= self._min_score]
        if k and len(ranked) > k:
            ranked = ranked[:k]

        ranked_ids = [node_id for node_id, _score in ranked]
        node_map = {node.id: node for node in base_result.nodes}
        nodes = [node_map[node_id] for node_id in ranked_ids if node_id in node_map]
        keep_ids = {node.id for node in nodes}
        edges = _filter_edges(base_result.edges, keep_ids, self._edge_policy)

        metadata = dict(base_result.metadata or {})
        metadata.update({"rerank_scores": dict(ranked), "strategy": "rerank"})

        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata=metadata,
        )


def _node_text(node: Node, fields: Sequence[str]) -> str:
    parts: List[str] = []
    for field in fields:
        value = node.properties.get(field)
        if value is None:
            continue
        if isinstance(value, (str, int, float)):
            parts.append(str(value))
        elif isinstance(value, (list, tuple)):
            parts.append(" ".join(str(item) for item in value if item is not None))
    if not parts:
        parts.append(node.id)
    return " ".join(parts)


def _filter_edges(edges: Iterable[Edge], keep_ids: set[str], policy: str) -> List[Edge]:
    if policy == "none":
        return list(edges)
    if policy == "either_in":
        return [edge for edge in edges if edge.src in keep_ids or edge.dst in keep_ids]
    if policy == "both_in":
        return [edge for edge in edges if edge.src in keep_ids and edge.dst in keep_ids]
    raise ValueError(f"Unknown edge_policy: {policy}")
