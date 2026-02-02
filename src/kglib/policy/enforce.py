from __future__ import annotations

from typing import Iterable, List, Tuple

from kglib.audit import AuditLogger
from kglib.core.models import Edge, Node, RetrievalResult
from kglib.policy.engine import PolicyEngine, PolicyViolation
from kglib.retrieval.base import Retriever
from kglib.store.base import GraphStore


class PolicyEnforcedGraphStore:
    def __init__(
        self,
        store: GraphStore,
        policy: PolicyEngine,
        on_violation: str = "raise",
        redact: bool = True,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        if on_violation not in {"raise", "skip"}:
            raise ValueError(f"Unknown policy violation handler: {on_violation}")
        self._store = store
        self._policy = policy
        self._on_violation = on_violation
        self._redact = redact
        self._audit = audit_logger

    def upsert_node(self, node: Node) -> None:
        if not self._policy.check_write_node(node):
            self._handle_violation(
                f"Write denied for node {node.id}",
                {
                    "operation": "upsert_node",
                    "node_id": node.id,
                    "node_type": node.type,
                },
            )
            return
        self._store.upsert_node(node)

    def upsert_nodes(self, nodes: Iterable[Node]) -> None:
        for node in nodes:
            self.upsert_node(node)

    def upsert_edge(self, edge: Edge) -> None:
        if not self._policy.check_write_edge(edge):
            self._handle_violation(
                f"Write denied for edge {edge.id}",
                {
                    "operation": "upsert_edge",
                    "edge_id": edge.id,
                    "edge_type": edge.type,
                    "src": edge.src,
                    "dst": edge.dst,
                },
            )
            return
        self._store.upsert_edge(edge)

    def upsert_edges(self, edges: Iterable[Edge]) -> None:
        for edge in edges:
            self.upsert_edge(edge)

    def query(self, query: str, params: dict | None = None) -> list[dict]:
        return self._store.query(query, params)

    def neighbors(self, node_id: str, hops: int = 1) -> List[Node | Edge]:
        items = self._store.neighbors(node_id, hops=hops)
        nodes = [item for item in items if isinstance(item, Node)]
        edges = [item for item in items if isinstance(item, Edge)]
        kept_nodes, kept_edges, stats = filter_graph_items(nodes, edges, self._policy, redact=self._redact)
        self._audit_filter("neighbors", stats, {"node_id": node_id, "hops": hops})
        return kept_nodes + kept_edges

    def subgraph(self, node_ids: list[str], depth: int = 1) -> List[Node | Edge]:
        items = self._store.subgraph(node_ids, depth=depth)
        nodes = [item for item in items if isinstance(item, Node)]
        edges = [item for item in items if isinstance(item, Edge)]
        kept_nodes, kept_edges, stats = filter_graph_items(nodes, edges, self._policy, redact=self._redact)
        self._audit_filter("subgraph", stats, {"node_ids": list(node_ids), "depth": depth})
        return kept_nodes + kept_edges

    def search_nodes(self, text: str, k: int = 10) -> List[Node]:
        search = getattr(self._store, "search_nodes", None)
        if not callable(search):
            raise NotImplementedError("GraphStore does not support search_nodes")
        nodes = list(search(text, k=k))
        kept = [node for node in nodes if self._policy.check_read_node(node)]
        if len(kept) != len(nodes):
            self._audit_filter(
                "search_nodes",
                {
                    "nodes_in": len(nodes),
                    "edges_in": 0,
                    "nodes_out": len(kept),
                    "edges_out": 0,
                    "nodes_dropped": len(nodes) - len(kept),
                    "edges_dropped": 0,
                },
                {"query": text, "k": k},
            )
        return [self._policy.redact_node(node) if self._redact else node for node in kept]

    def iter_nodes(self) -> List[Node]:
        getter = getattr(self._store, "iter_nodes", None)
        if not callable(getter):
            raise NotImplementedError("GraphStore does not support iter_nodes")
        nodes = list(getter())
        kept = [node for node in nodes if self._policy.check_read_node(node)]
        if len(kept) != len(nodes):
            self._audit_filter(
                "iter_nodes",
                {
                    "nodes_in": len(nodes),
                    "edges_in": 0,
                    "nodes_out": len(kept),
                    "edges_out": 0,
                    "nodes_dropped": len(nodes) - len(kept),
                    "edges_dropped": 0,
                },
                {},
            )
        return [self._policy.redact_node(node) if self._redact else node for node in kept]

    def iter_edges(self) -> List[Edge]:
        getter = getattr(self._store, "iter_edges", None)
        if not callable(getter):
            raise NotImplementedError("GraphStore does not support iter_edges")
        edges = list(getter())
        nodes = getattr(self._store, "iter_nodes", None)
        node_map = {node.id: node for node in nodes()} if callable(nodes) else {}
        kept: List[Edge] = []
        for edge in edges:
            src = node_map.get(edge.src)
            dst = node_map.get(edge.dst)
            if not self._policy.check_read_edge(edge, src=src, dst=dst):
                continue
            if src and not self._policy.check_read_node(src):
                continue
            if dst and not self._policy.check_read_node(dst):
                continue
            kept.append(self._policy.redact_edge(edge) if self._redact else edge)
        if len(kept) != len(edges):
            self._audit_filter(
                "iter_edges",
                {
                    "nodes_in": len(node_map),
                    "edges_in": len(edges),
                    "nodes_out": len(node_map),
                    "edges_out": len(kept),
                    "nodes_dropped": 0,
                    "edges_dropped": len(edges) - len(kept),
                },
                {},
            )
        return kept

    def dump(self) -> dict:
        nodes = self.iter_nodes()
        edges = self.iter_edges()
        return {
            "nodes": [node.model_dump() for node in nodes],
            "edges": [edge.model_dump() for edge in edges],
        }

    def load(self, data: dict) -> None:
        for node_data in data.get("nodes", []):
            try:
                node = Node(**node_data)
            except Exception:
                continue
            self.upsert_node(node)
        for edge_data in data.get("edges", []):
            try:
                edge = Edge(**edge_data)
            except Exception:
                continue
            self.upsert_edge(edge)

    def close(self) -> None:
        closer = getattr(self._store, "close", None)
        if callable(closer):
            closer()

    def _handle_violation(self, message: str, details: dict | None = None) -> None:
        self._audit_violation(message, details or {})
        if self._on_violation == "raise":
            raise PolicyViolation(message)

    def _audit_violation(self, message: str, details: dict) -> None:
        if self._audit is None:
            return
        payload = {"message": message} | details
        self._audit.log("policy_violation", "deny", payload)

    def _audit_filter(self, operation: str, stats: dict, details: dict) -> None:
        if self._audit is None:
            return
        if stats.get("nodes_dropped", 0) <= 0 and stats.get("edges_dropped", 0) <= 0:
            return
        payload = {"operation": operation, **details, **stats}
        self._audit.log("policy_filter", "deny", payload)


class PolicyEnforcedRetriever(Retriever):
    def __init__(
        self,
        base: Retriever,
        policy: PolicyEngine,
        redact: bool = True,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._base = base
        self._policy = policy
        self._redact = redact
        self._audit = audit_logger

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        result = self._base.retrieve(query, k=k, strategy=strategy)
        nodes, edges, stats = filter_graph_items(result.nodes, result.edges, self._policy, redact=self._redact)
        metadata = dict(result.metadata or {})
        metadata["policy"] = stats | {"redacted": self._redact}
        self._audit_filter(query, k, strategy, stats)
        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata=metadata,
        )

    def _audit_filter(self, query: str, k: int, strategy: str | None, stats: dict) -> None:
        if self._audit is None:
            return
        if stats.get("nodes_dropped", 0) <= 0 and stats.get("edges_dropped", 0) <= 0:
            return
        payload = {
            "operation": "retrieve",
            "query": query,
            "k": k,
            "strategy": strategy,
            **stats,
        }
        self._audit.log("policy_filter", "deny", payload)


def filter_graph_items(
    nodes: Iterable[Node],
    edges: Iterable[Edge],
    policy: PolicyEngine,
    redact: bool = True,
) -> Tuple[List[Node], List[Edge], dict]:
    node_list = list(nodes)
    edge_list = list(edges)
    node_by_id = {node.id: node for node in node_list}

    kept_nodes: List[Node] = []
    allowed_ids: set[str] = set()
    for node in node_list:
        if not policy.check_read_node(node):
            continue
        allowed_ids.add(node.id)
        kept_nodes.append(policy.redact_node(node) if redact else node)

    kept_edges: List[Edge] = []
    for edge in edge_list:
        if edge.src not in allowed_ids or edge.dst not in allowed_ids:
            continue
        src = node_by_id.get(edge.src)
        dst = node_by_id.get(edge.dst)
        if not policy.check_read_edge(edge, src=src, dst=dst):
            continue
        kept_edges.append(policy.redact_edge(edge) if redact else edge)

    stats = {
        "nodes_in": len(node_list),
        "edges_in": len(edge_list),
        "nodes_out": len(kept_nodes),
        "edges_out": len(kept_edges),
        "nodes_dropped": len(node_list) - len(kept_nodes),
        "edges_dropped": len(edge_list) - len(kept_edges),
    }
    return kept_nodes, kept_edges, stats


def _filter_items(items: Iterable[Node | Edge], policy: PolicyEngine, redact: bool) -> List[Node | Edge]:
    nodes = [item for item in items if isinstance(item, Node)]
    edges = [item for item in items if isinstance(item, Edge)]
    kept_nodes, kept_edges, _stats = filter_graph_items(nodes, edges, policy, redact=redact)
    return kept_nodes + kept_edges
