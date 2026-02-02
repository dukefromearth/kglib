from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever


class EnsembleRetriever(Retriever):
    """Combine multiple retrievers with reciprocal-rank fusion (RRF)."""

    def __init__(
        self,
        retrievers: Sequence[Tuple[str, Retriever]],
        rrf_k: int = 60,
        per_retriever_k: int | None = None,
        edge_policy: str = "both_in",
        weights: Mapping[str, float] | None = None,
        ignore_errors: bool = False,
    ) -> None:
        if not retrievers:
            raise ValueError("At least one retriever is required")
        names = [name for name, _ in retrievers]
        if len(names) != len(set(names)):
            raise ValueError("Retriever names must be unique")
        self._retrievers = list(retrievers)
        self._rrf_k = rrf_k
        self._per_retriever_k = per_retriever_k
        self._edge_policy = edge_policy
        self._weights = dict(weights or {})
        self._ignore_errors = ignore_errors

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        per_k = self._per_retriever_k or k
        results: List[Tuple[str, RetrievalResult]] = []
        errors: Dict[str, str] = {}
        for name, retriever in self._retrievers:
            try:
                results.append((name, retriever.retrieve(query, k=per_k, strategy=strategy)))
            except Exception as exc:
                if not self._ignore_errors:
                    raise
                errors[name] = str(exc)

        node_map: Dict[str, Node] = {}
        edge_map: Dict[str, Edge] = {}
        scores: Dict[str, float] = defaultdict(float)
        ranks: Dict[str, Dict[str, int]] = defaultdict(dict)

        for name, result in results:
            weight = float(self._weights.get(name, 1.0))
            for rank, node in enumerate(result.nodes, start=1):
                node_map.setdefault(node.id, node)
                scores[node.id] += weight / (self._rrf_k + rank)
                ranks[node.id][name] = rank
            for edge in result.edges:
                edge_map.setdefault(edge.id, edge)

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if k and len(ordered) > k:
            ordered = ordered[:k]
        nodes = [node_map[node_id] for node_id, _score in ordered if node_id in node_map]
        keep_ids = {node.id for node in nodes}
        edges = _filter_edges(edge_map.values(), keep_ids, self._edge_policy)

        metadata = {
            "scores": dict(ordered),
            "ranks": ranks,
            "strategy": "ensemble",
            "retrievers": [name for name, _ in self._retrievers],
        }
        if errors:
            metadata["errors"] = errors

        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata=metadata,
        )


def _filter_edges(edges: Iterable[Edge], keep_ids: set[str], policy: str) -> List[Edge]:
    if policy == "none":
        return list(edges)
    if policy == "either_in":
        return [edge for edge in edges if edge.src in keep_ids or edge.dst in keep_ids]
    if policy == "both_in":
        return [edge for edge in edges if edge.src in keep_ids and edge.dst in keep_ids]
    raise ValueError(f"Unknown edge_policy: {policy}")
