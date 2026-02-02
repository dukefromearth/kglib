from __future__ import annotations

from typing import Iterable, List

from kglib.core.models import Edge, Node
from kglib.store.bolt_store import prov_payload, records_to_graph, safe_label


class MemgraphGraphStore:
    """Memgraph GraphStore adapter using the Neo4j Bolt protocol."""

    def __init__(self, uri: str, user: str = "", password: str = "") -> None:
        try:
            from neo4j import GraphDatabase  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "neo4j driver is required for Memgraph. Install with: pip install 'kglib[memgraph]'"
            ) from exc
        auth = (user, password) if user or password else None
        self._driver = GraphDatabase.driver(uri, auth=auth)

    def close(self) -> None:
        self._driver.close()

    def upsert_node(self, node: Node) -> None:
        label = safe_label(node.type)
        cypher = (
            f"MERGE (n:{label} {{id: $id}}) "
            "SET n += $props, n.provenance = $prov"
        )
        with self._driver.session() as session:
            session.run(cypher, id=node.id, props=node.properties, prov=prov_payload(node.provenance))

    def upsert_nodes(self, nodes: Iterable[Node]) -> None:
        for node in nodes:
            self.upsert_node(node)

    def upsert_edge(self, edge: Edge) -> None:
        rel = safe_label(edge.type)
        cypher = (
            "MATCH (s {id: $src}), (t {id: $dst}) "
            f"MERGE (s)-[r:{rel} {{id: $id}}]->(t) "
            "SET r += $props, r.provenance = $prov"
        )
        with self._driver.session() as session:
            session.run(
                cypher,
                id=edge.id,
                src=edge.src,
                dst=edge.dst,
                props=edge.properties,
                prov=prov_payload(edge.provenance),
            )

    def upsert_edges(self, edges: Iterable[Edge]) -> None:
        for edge in edges:
            self.upsert_edge(edge)

    def query(self, query: str, params: dict | None = None) -> list[dict]:
        with self._driver.session() as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def neighbors(self, node_id: str, hops: int = 1) -> List[Node | Edge]:
        cypher = (
            "MATCH (n {id: $id})-[r*1..$hops]-(m) "
            "RETURN n, m, r"
        )
        with self._driver.session() as session:
            records = session.run(cypher, id=node_id, hops=hops)
            return records_to_graph(records)

    def subgraph(self, node_ids: list[str], depth: int = 1) -> List[Node | Edge]:
        cypher = (
            "MATCH (n) WHERE n.id IN $ids "
            "CALL { WITH n MATCH (n)-[r*1..$depth]-(m) RETURN n, m, r } "
            "RETURN n, m, r"
        )
        with self._driver.session() as session:
            records = session.run(cypher, ids=node_ids, depth=depth)
            return records_to_graph(records)

    def search_nodes(self, text: str, k: int = 10, property_name: str = "name") -> List[Node]:
        label = safe_label(property_name)
        cypher = (
            f"MATCH (n) WHERE toLower(n.{label}) CONTAINS toLower($q) "
            "RETURN n LIMIT $k"
        )
        with self._driver.session() as session:
            records = session.run(cypher, q=text, k=k)
            items = records_to_graph(records)
        return [item for item in items if isinstance(item, Node)]
