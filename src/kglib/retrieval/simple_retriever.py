from __future__ import annotations

from typing import List

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever
from kglib.store.base import GraphStore


class SimpleGraphRetriever(Retriever):
    def __init__(self, graph_store: GraphStore, depth: int = 1) -> None:
        self._graph_store = graph_store
        self._depth = depth

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        if not hasattr(self._graph_store, "search_nodes"):
            raise NotImplementedError("GraphStore does not support search_nodes")
        nodes: List[Node] = self._graph_store.search_nodes(query, k=k)  # type: ignore[attr-defined]
        node_ids = [node.id for node in nodes]
        graph_items = self._graph_store.subgraph(node_ids, depth=self._depth) if node_ids else []
        nodes = [item for item in graph_items if isinstance(item, Node)]
        edges: List[Edge] = [item for item in graph_items if isinstance(item, Edge)]
        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata={"strategy": "graph"},
        )
