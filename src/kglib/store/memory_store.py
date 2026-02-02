from __future__ import annotations

from typing import Iterable, List

import networkx as nx

from kglib.core.models import Edge, Node


class InMemoryGraphStore:
    def __init__(self) -> None:
        self._graph = nx.MultiDiGraph()

    def upsert_node(self, node: Node) -> None:
        self._graph.add_node(node.id, node=node)

    def upsert_nodes(self, nodes: Iterable[Node]) -> None:
        for node in nodes:
            self.upsert_node(node)

    def upsert_edge(self, edge: Edge) -> None:
        self._graph.add_edge(edge.src, edge.dst, key=edge.id, edge=edge)

    def upsert_edges(self, edges: Iterable[Edge]) -> None:
        for edge in edges:
            self.upsert_edge(edge)

    def query(self, query: str, params: dict | None = None) -> list[dict]:
        raise NotImplementedError("InMemoryGraphStore does not support query language")

    def neighbors(self, node_id: str, hops: int = 1) -> List[Node | Edge]:
        if node_id not in self._graph:
            return []
        results: List[Node | Edge] = []
        nodes_in_scope = set(
            nx.single_source_shortest_path_length(self._graph, node_id, cutoff=hops).keys()
        )
        for neighbor in nodes_in_scope:
            node = self._graph.nodes[neighbor].get("node")
            if node is not None:
                results.append(node)
        for src, dst, _key, data in self._graph.edges(keys=True, data=True):
            if src in nodes_in_scope and dst in nodes_in_scope:
                edge = data.get("edge")
                if edge is not None:
                    results.append(edge)
        return results

    def subgraph(self, node_ids: list[str], depth: int = 1) -> List[Node | Edge]:
        seen_nodes: set[str] = set()
        results: List[Node | Edge] = []
        for node_id in node_ids:
            if node_id not in self._graph:
                continue
            for neighbor in nx.single_source_shortest_path_length(self._graph, node_id, cutoff=depth):
                if neighbor in seen_nodes:
                    continue
                seen_nodes.add(neighbor)
                node = self._graph.nodes[neighbor].get("node")
                if node is not None:
                    results.append(node)
        for src, dst, key, data in self._graph.edges(keys=True, data=True):
            if src in seen_nodes and dst in seen_nodes:
                edge = data.get("edge")
                if edge is not None:
                    results.append(edge)
        return results

    def search_nodes(self, text: str, k: int = 10) -> List[Node]:
        matches: List[tuple[float, Node]] = []
        query = text.lower()
        for _, data in self._graph.nodes(data=True):
            node = data.get("node")
            if node is None:
                continue
            haystack = " ".join(
                str(value) for value in node.properties.values() if isinstance(value, (str, int, float))
            ).lower()
            if query in haystack:
                matches.append((1.0, node))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [node for _, node in matches[:k]]

    def dump(self) -> dict:
        nodes = []
        edges = []
        for _, data in self._graph.nodes(data=True):
            node = data.get("node")
            if node is not None:
                nodes.append(node.model_dump())
        for _src, _dst, _key, data in self._graph.edges(keys=True, data=True):
            edge = data.get("edge")
            if edge is not None:
                edges.append(edge.model_dump())
        return {"nodes": nodes, "edges": edges}

    def iter_nodes(self) -> List[Node]:
        nodes: List[Node] = []
        for _, data in self._graph.nodes(data=True):
            node = data.get("node")
            if node is not None:
                nodes.append(node)
        return nodes

    def iter_edges(self) -> List[Edge]:
        edges: List[Edge] = []
        for _src, _dst, _key, data in self._graph.edges(keys=True, data=True):
            edge = data.get("edge")
            if edge is not None:
                edges.append(edge)
        return edges

    def load(self, data: dict, strict: bool = False, drop_dangling_edges: bool = False) -> dict:
        import warnings

        nodes_to_upsert: List[Node] = []
        edges_to_upsert: List[Edge] = []
        skipped_nodes = 0
        skipped_edges = 0
        dangling_edges = 0
        for node_data in data.get("nodes", []):
            try:
                node = Node(**node_data)
            except Exception:
                skipped_nodes += 1
                continue
            nodes_to_upsert.append(node)
        for edge_data in data.get("edges", []):
            try:
                edge = Edge(**edge_data)
            except Exception:
                skipped_edges += 1
                continue
            edges_to_upsert.append(edge)
        node_ids = {node.id for node in nodes_to_upsert}
        for edge in edges_to_upsert:
            if edge.src not in node_ids or edge.dst not in node_ids:
                dangling_edges += 1
        if strict and (skipped_nodes or skipped_edges or (dangling_edges and not drop_dangling_edges)):
            raise ValueError(
                "InMemoryGraphStore.load rejected "
                f"{skipped_nodes} nodes, {skipped_edges} edges, and {dangling_edges} dangling edges"
            )
        self._graph.clear()
        for node in nodes_to_upsert:
            self.upsert_node(node)
        for edge in edges_to_upsert:
            if drop_dangling_edges and (edge.src not in node_ids or edge.dst not in node_ids):
                continue
            self.upsert_edge(edge)
        if skipped_nodes or skipped_edges:
            warnings.warn(
                "InMemoryGraphStore.load skipped "
                f"{skipped_nodes} nodes and {skipped_edges} edges due to validation errors",
                RuntimeWarning,
            )
        if dangling_edges and not drop_dangling_edges:
            warnings.warn(
                f"InMemoryGraphStore.load detected {dangling_edges} dangling edges",
                RuntimeWarning,
            )
        return {
            "nodes_loaded": len(nodes_to_upsert),
            "edges_loaded": len(edges_to_upsert) - (dangling_edges if drop_dangling_edges else 0),
            "nodes_skipped": skipped_nodes,
            "edges_skipped": skipped_edges,
            "edges_dangling": dangling_edges,
        }
