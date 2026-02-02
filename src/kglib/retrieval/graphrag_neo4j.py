from __future__ import annotations

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever
from kglib.store.neo4j_store import Neo4jGraphStore


class Neo4jGraphRAGRetriever(Retriever):
    def __init__(self, store: Neo4jGraphStore, name_property: str = "name") -> None:
        self._store = store
        self._name_property = name_property

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        cypher = (
            "MATCH (n) "
            f"WHERE toLower(n.{self._name_property}) CONTAINS toLower($q) "
            "RETURN n LIMIT $k"
        )
        records = self._store.query(cypher, {"q": query, "k": k})
        node_ids = []
        for record in records:
            node_obj = record.get("n")
            if node_obj is not None and node_obj.get("id") is not None:
                node_ids.append(node_obj.get("id"))
        graph_items = self._store.subgraph(node_ids, depth=1) if node_ids else []
        nodes = [item for item in graph_items if isinstance(item, Node)]
        edges = [item for item in graph_items if isinstance(item, Edge)]
        return RetrievalResult(nodes=nodes, edges=edges, citations=[n.provenance for n in nodes if n.provenance])
