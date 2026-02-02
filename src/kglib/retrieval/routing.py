from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Mapping, Protocol

from kglib.core.models import RetrievalResult
from kglib.retrieval.base import Retriever


class QueryClassifier(Protocol):
    def classify(self, query: str) -> str: ...


_CODE_HINTS = {
    "file",
    "path",
    "module",
    "class",
    "function",
    "method",
    "defined",
    "definition",
    "implement",
    "implemented",
    "symbol",
    "signature",
    "docstring",
    "import",
    "location",
}

_GRAPH_HINTS = {
    "relationship",
    "related",
    "depend",
    "depends",
    "depends on",
    "dependency",
    "impact",
    "affected",
    "connect",
    "connected",
    "neighbor",
    "neighbors",
    "edge",
    "graph",
    "subgraph",
    "lineage",
    "provenance",
    "ownership",
    "calls",
}


@dataclass(frozen=True)
class SimpleQueryClassifier:
    """Heuristic query classifier for routing between retrievers."""

    def classify(self, query: str) -> str:
        text = query.lower()
        tokens = set(re.findall(r"[A-Za-z0-9_]+", text))
        if any(hint in text for hint in _GRAPH_HINTS):
            return "graph"
        if any(hint in tokens for hint in _CODE_HINTS):
            return "lexical"
        if '"' in query or "`" in query or "::" in query:
            return "lexical"
        if len(tokens) <= 3:
            return "lexical"
        return "hybrid"


class RoutingRetriever(Retriever):
    """Route queries to retrievers based on a classifier."""

    def __init__(
        self,
        routes: Mapping[str, Retriever],
        classifier: QueryClassifier | None = None,
        default_strategy: str = "hybrid",
        fallback: Retriever | None = None,
        fallback_on_empty: bool = True,
    ) -> None:
        if not routes:
            raise ValueError("At least one route is required")
        self._routes = dict(routes)
        self._classifier = classifier or SimpleQueryClassifier()
        self._default = default_strategy
        self._fallback = fallback
        self._fallback_on_empty = fallback_on_empty

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        chosen = strategy or self._classifier.classify(query)
        retriever = self._routes.get(chosen) or self._routes.get(self._default)
        if retriever is None:
            raise ValueError(f"No retriever configured for strategy '{chosen}' or default '{self._default}'")
        result = retriever.retrieve(query, k=k, strategy=chosen)
        if self._fallback and self._fallback_on_empty and not result.nodes:
            result = self._fallback.retrieve(query, k=k, strategy=chosen)
        meta = dict(result.metadata or {})
        meta.update({"strategy": chosen, "router": "routing"})
        result.metadata = meta
        return result


def route_from_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    total = sum(max(weight, 0.0) for weight in weights.values())
    if total <= 0:
        return {name: 1.0 / max(len(weights), 1) for name in weights}
    return {name: max(weight, 0.0) / total for name, weight in weights.items()}
