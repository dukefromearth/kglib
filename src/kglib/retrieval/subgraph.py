from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Dict, Iterable, Mapping, Sequence, Tuple, List

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever


DEFAULT_EDGE_PRIORITY: Tuple[str, ...] = (
    "DEFINES",
    "CALLS",
    "TESTED_BY",
    "EXAMPLE_OF",
    "DOCUMENTS",
    "IMPORTS",
)

DEFAULT_NODE_PRIORITY: Tuple[str, ...] = (
    "Function",
    "Method",
    "Class",
    "Module",
    "DocBlock",
    "TestCase",
    "ExampleScript",
    "CLICommand",
)


@dataclass(frozen=True)
class SubgraphBudget:
    max_nodes: int | None = None
    max_edges: int | None = None
    edge_type_priority: Sequence[str] = DEFAULT_EDGE_PRIORITY
    node_type_priority: Sequence[str] = DEFAULT_NODE_PRIORITY
    score_decay: float = 0.85
    max_hops: int | None = None
    keep_seeds: bool = True
    edge_policy: str = "both_in"


class BudgetedRetriever(Retriever):
    """Apply deterministic subgraph budgeting to any retriever output."""

    def __init__(self, base: Retriever, budget: SubgraphBudget) -> None:
        self._base = base
        self._budget = budget

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        base_result = self._base.retrieve(query, k=k, strategy=strategy)
        seed_scores = extract_seed_scores(base_result)
        nodes, edges, node_scores = budget_subgraph(
            base_result.nodes,
            base_result.edges,
            seed_scores=seed_scores,
            budget=self._budget,
        )
        metadata = dict(base_result.metadata or {})
        metadata.update(
            {
                "budget": _budget_metadata(self._budget, base_result, nodes, edges, seed_scores),
                "budget_scores": node_scores,
            }
        )
        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata=metadata,
        )


def extract_seed_scores(result: RetrievalResult) -> Dict[str, float]:
    metadata = result.metadata or {}
    for key in ("rerank_scores", "scores", "vector_scores", "lexical_scores"):
        raw = metadata.get(key)
        scores = _coerce_score_map(raw)
        if scores:
            return scores
    return {}


def budget_subgraph(
    nodes: Sequence[Node],
    edges: Sequence[Edge],
    seed_scores: Mapping[str, float] | None = None,
    budget: SubgraphBudget | None = None,
) -> Tuple[List[Node], List[Edge], Dict[str, float]]:
    node_list = list(nodes)
    edge_list = list(edges)
    if budget is None:
        return node_list, edge_list, {}
    if not node_list:
        return [], [], {}

    node_map = {node.id: node for node in node_list}
    adjacency = _build_adjacency(edge_list, node_map)

    base_scores, scores_from_metadata = _seed_scores(
        seed_scores, node_list, node_map
    )

    if scores_from_metadata:
        decay = max(0.0, min(1.0, float(budget.score_decay)))
        node_scores = _propagate_scores(
            adjacency, base_scores, decay=decay, max_hops=budget.max_hops
        )
        for node_id in node_map:
            node_scores.setdefault(node_id, 0.0)
    else:
        node_scores = base_scores

    ranked_ids = _rank_nodes(
        node_list,
        node_map,
        node_scores,
        base_scores,
        budget,
    )
    kept_ids = set(ranked_ids)
    kept_nodes = [node_map[node_id] for node_id in ranked_ids if node_id in node_map]

    kept_edges = _rank_edges(edge_list, kept_ids, node_scores, budget)
    kept_scores = {node_id: node_scores.get(node_id, 0.0) for node_id in ranked_ids}
    return kept_nodes, kept_edges, kept_scores


def _coerce_score_map(raw) -> Dict[str, float]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                items.append((item[0], item[1]))
    else:
        return {}
    scores: Dict[str, float] = {}
    for key, value in items:
        if key is None:
            continue
        try:
            score = float(value)
        except Exception:
            continue
        if score < 0:
            score = 0.0
        scores[str(key)] = score
    return scores


def _seed_scores(
    seed_scores: Mapping[str, float] | None,
    node_list: Sequence[Node],
    node_map: Mapping[str, Node],
) -> Tuple[Dict[str, float], bool]:
    if not seed_scores:
        base_scores = {node.id: 1.0 / (idx + 1) for idx, node in enumerate(node_list)}
        return base_scores, False
    cleaned = _coerce_score_map(seed_scores)
    filtered = {node_id: score for node_id, score in cleaned.items() if node_id in node_map}
    if not filtered:
        base_scores = {node.id: 1.0 / (idx + 1) for idx, node in enumerate(node_list)}
        return base_scores, False
    return filtered, True


def _build_adjacency(edges: Iterable[Edge], node_map: Mapping[str, Node]) -> Dict[str, List[str]]:
    adjacency: Dict[str, List[str]] = {}
    for edge in edges:
        if edge.src not in node_map or edge.dst not in node_map:
            continue
        adjacency.setdefault(edge.src, []).append(edge.dst)
        adjacency.setdefault(edge.dst, []).append(edge.src)
    return adjacency


def _propagate_scores(
    adjacency: Mapping[str, Iterable[str]],
    seed_scores: Mapping[str, float],
    decay: float,
    max_hops: int | None,
) -> Dict[str, float]:
    scores: Dict[str, float] = {node_id: float(score) for node_id, score in seed_scores.items()}
    heap: List[Tuple[float, str, int]] = []
    for node_id, score in scores.items():
        if score <= 0:
            continue
        heapq.heappush(heap, (-score, node_id, 0))

    while heap:
        neg_score, node_id, hop = heapq.heappop(heap)
        score = -neg_score
        if score < scores.get(node_id, 0.0) - 1e-12:
            continue
        if max_hops is not None and hop >= max_hops:
            continue
        for neighbor in adjacency.get(node_id, []):
            new_score = score * decay
            if new_score <= scores.get(neighbor, 0.0):
                continue
            scores[neighbor] = new_score
            heapq.heappush(heap, (-new_score, neighbor, hop + 1))
    return scores


def _rank_nodes(
    node_list: Sequence[Node],
    node_map: Mapping[str, Node],
    node_scores: Mapping[str, float],
    seed_scores: Mapping[str, float],
    budget: SubgraphBudget,
) -> List[str]:
    if budget.max_nodes is None or budget.max_nodes >= len(node_list):
        return [node.id for node in node_list]
    if budget.max_nodes <= 0:
        return []

    type_rank = {t: idx for idx, t in enumerate(budget.node_type_priority)}

    def sort_key(node_id: str) -> Tuple[float, int, str]:
        node = node_map[node_id]
        return (
            -node_scores.get(node_id, 0.0),
            type_rank.get(node.type, len(type_rank)),
            node_id,
        )

    seed_ids = [node_id for node_id in seed_scores if node_id in node_map]
    seed_set = set(seed_ids)
    ordered_ids: List[str] = []

    if budget.keep_seeds and seed_ids:
        ordered_ids.extend(sorted(seed_ids, key=sort_key))
        if len(ordered_ids) >= budget.max_nodes:
            return ordered_ids[: budget.max_nodes]

    remaining_ids = [node.id for node in node_list if node.id not in seed_set]
    ordered_ids.extend(sorted(remaining_ids, key=sort_key))
    return ordered_ids[: budget.max_nodes]


def _rank_edges(
    edges: Sequence[Edge],
    keep_ids: set[str],
    node_scores: Mapping[str, float],
    budget: SubgraphBudget,
) -> List[Edge]:
    if budget.edge_policy == "none":
        eligible = list(edges)
    elif budget.edge_policy == "either_in":
        eligible = [edge for edge in edges if edge.src in keep_ids or edge.dst in keep_ids]
    else:
        eligible = [edge for edge in edges if edge.src in keep_ids and edge.dst in keep_ids]

    if budget.max_edges is None or len(eligible) <= budget.max_edges:
        return eligible
    if budget.max_edges <= 0:
        return []

    priority = {edge_type: idx for idx, edge_type in enumerate(budget.edge_type_priority)}

    def edge_key(edge: Edge) -> Tuple[int, float, str]:
        rank = priority.get(edge.type, len(priority))
        score = max(node_scores.get(edge.src, 0.0), node_scores.get(edge.dst, 0.0))
        return (rank, -score, edge.id)

    ordered = sorted(eligible, key=edge_key)
    return ordered[: budget.max_edges]


def _budget_metadata(
    budget: SubgraphBudget,
    base: RetrievalResult,
    nodes: Sequence[Node],
    edges: Sequence[Edge],
    seed_scores: Mapping[str, float],
) -> Dict[str, object]:
    top_seeds = sorted(seed_scores.items(), key=lambda item: item[1], reverse=True)[:20]
    return {
        "max_nodes": budget.max_nodes,
        "max_edges": budget.max_edges,
        "edge_policy": budget.edge_policy,
        "edge_priority": list(budget.edge_type_priority),
        "node_priority": list(budget.node_type_priority),
        "score_decay": budget.score_decay,
        "max_hops": budget.max_hops,
        "keep_seeds": budget.keep_seeds,
        "total_nodes": len(base.nodes),
        "total_edges": len(base.edges),
        "kept_nodes": len(nodes),
        "kept_edges": len(edges),
        "seed_nodes": [node_id for node_id, _score in top_seeds],
    }
