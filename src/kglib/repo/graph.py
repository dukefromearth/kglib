from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

from kglib.core.models import Edge, Node
from kglib.retrieval.lexical import BM25Index, DEFAULT_TEXT_FIELDS
from kglib.store.memory_store import InMemoryGraphStore

DEFAULT_SYMBOL_TYPES: tuple[str, ...] = (
    "Module",
    "Class",
    "Function",
    "Method",
    "Interface",
    "TypeAlias",
    "Enum",
    "Namespace",
)
PREFERRED_SYMBOL_TYPES: tuple[str, ...] = (
    "Function",
    "Method",
    "Class",
    "Interface",
    "TypeAlias",
    "Enum",
    "Namespace",
    "Module",
)


@dataclass(frozen=True)
class RepoGraphConfig:
    symbol_types: tuple[str, ...] = DEFAULT_SYMBOL_TYPES
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS


class RepoGraph:
    """In-memory helper for repo graphs (symbol search + relation queries)."""

    def __init__(
        self,
        nodes: Iterable[Node],
        edges: Iterable[Edge],
        config: RepoGraphConfig | None = None,
    ) -> None:
        self._config = config or RepoGraphConfig()
        self._nodes: List[Node] = list(nodes)
        self._edges: List[Edge] = list(edges)
        self._node_by_id = {node.id: node for node in self._nodes}
        self._name_index: dict[str, list[str]] = {}
        self._edges_by_src: dict[str, list[Edge]] = {}
        self._edges_by_dst: dict[str, list[Edge]] = {}
        self._bm25 = BM25Index(self._nodes, text_fields=self._config.text_fields)
        self._build_indices()

    @classmethod
    def from_store(cls, store) -> "RepoGraph":
        getter_nodes = getattr(store, "iter_nodes", None)
        getter_edges = getattr(store, "iter_edges", None)
        if not callable(getter_nodes) or not callable(getter_edges):
            raise ValueError("Store does not support iter_nodes/iter_edges")
        return cls(getter_nodes(), getter_edges())

    @classmethod
    def from_graph_json(
        cls,
        payload: dict,
        strict: bool = False,
        drop_dangling_edges: bool = False,
    ) -> tuple["RepoGraph", dict]:
        store = InMemoryGraphStore()
        stats = store.load(payload, strict=strict, drop_dangling_edges=drop_dangling_edges)
        return cls.from_store(store), stats

    def search_symbols(
        self,
        query: str,
        k: int = 10,
        types: Sequence[str] | None = None,
    ) -> List[Node]:
        if not query:
            return []
        allowed = self._allowed_types(types)
        results: List[Node] = []
        seen: set[str] = set()

        for node in self._exact_matches(query, allowed):
            results.append(node)
            seen.add(node.id)
            if len(results) >= k:
                return results

        hits = self._bm25.search(query, k=max(k * 3, 10))
        for node_id, _score in hits:
            if node_id in seen:
                continue
            node = self._node_by_id.get(node_id)
            if node is None:
                continue
            if allowed is not None and node.type not in allowed:
                continue
            results.append(node)
            seen.add(node.id)
            if len(results) >= k:
                break
        return results

    def resolve_symbol(self, symbol: str, types: Sequence[str] | None = None) -> Node | None:
        if symbol in self._node_by_id:
            return self._node_by_id[symbol]
        allowed = self._allowed_types(types)
        candidates = self._exact_matches(symbol, allowed)
        if candidates:
            return self._choose_candidate(candidates, symbol)
        hits = self.search_symbols(symbol, k=1, types=types)
        return hits[0] if hits else None

    def get_definition(self, symbol: Node | str) -> Node | None:
        return self._resolve(symbol)

    def get_defining_modules(self, symbol: Node | str, k: int | None = None) -> List[Node]:
        return self._related_nodes(symbol, edge_type="DEFINES", direction="in", k=k)

    def get_callers(self, symbol: Node | str, k: int | None = None) -> List[Node]:
        return self._related_nodes(symbol, edge_type="CALLS", direction="in", k=k)

    def get_tests(self, symbol: Node | str, k: int | None = None) -> List[Node]:
        return self._related_nodes(symbol, edge_type="TESTED_BY", direction="out", k=k)

    def get_examples(self, symbol: Node | str, k: int | None = None) -> List[Node]:
        return self._related_nodes(symbol, edge_type="EXAMPLE_OF", direction="in", k=k)

    def get_docs(self, symbol: Node | str, k: int | None = None) -> List[Node]:
        return self._related_nodes(symbol, edge_type="DOCUMENTS", direction="in", k=k)

    def get_usage(self, symbol: Node | str, k: int | None = None) -> dict[str, List[Node]]:
        return {
            "callers": self.get_callers(symbol, k=k),
            "tests": self.get_tests(symbol, k=k),
            "examples": self.get_examples(symbol, k=k),
        }

    def stats(self) -> dict:
        node_type_counts = _count_types(self._nodes)
        edge_type_counts = _count_types(self._edges, attr="type")
        return {
            "nodes": len(self._nodes),
            "edges": len(self._edges),
            "node_types": node_type_counts,
            "edge_types": edge_type_counts,
        }

    def summary(self, top_n: int = 5) -> dict:
        node_type_counts = _count_types(self._nodes)
        edge_type_counts = _count_types(self._edges, attr="type")
        doc_blocks = node_type_counts.get("DocBlock", 0)
        symbols = sum(
            count for node_type, count in node_type_counts.items() if node_type in DEFAULT_SYMBOL_TYPES
        )
        unique_paths = len({_node_path(node) for node in self._nodes if _node_path(node)})
        return {
            "nodes": len(self._nodes),
            "edges": len(self._edges),
            "doc_blocks": doc_blocks,
            "symbols": symbols,
            "unique_paths": unique_paths,
            "top_node_types": _top_counts(node_type_counts, top_n),
            "top_edge_types": _top_counts(edge_type_counts, top_n),
        }
    def _build_indices(self) -> None:
        for node in self._nodes:
            for key in self._index_keys(node):
                bucket = self._name_index.setdefault(key, [])
                bucket.append(node.id)
        for edge in self._edges:
            self._edges_by_src.setdefault(edge.src, []).append(edge)
            self._edges_by_dst.setdefault(edge.dst, []).append(edge)

    def _index_keys(self, node: Node) -> List[str]:
        keys = []
        for value in (node.id, node.properties.get("name"), node.properties.get("qualname")):
            if value:
                keys.append(str(value).lower())
        return keys

    def _allowed_types(self, types: Sequence[str] | None) -> set[str] | None:
        if types is None:
            if self._config.symbol_types:
                return set(self._config.symbol_types)
            return None
        if not types:
            return None
        return set(types)

    def _exact_matches(self, query: str, allowed: set[str] | None) -> List[Node]:
        key = query.lower()
        node_ids = self._name_index.get(key, [])
        if not node_ids:
            return []
        nodes = [self._node_by_id[node_id] for node_id in node_ids if node_id in self._node_by_id]
        if allowed is not None:
            nodes = [node for node in nodes if node.type in allowed]
        nodes.sort(key=lambda node: node.id)
        return nodes

    def _choose_candidate(self, candidates: List[Node], symbol: str) -> Node:
        for node in candidates:
            if node.properties.get("qualname") == symbol or node.properties.get("name") == symbol:
                return node
        for preferred in PREFERRED_SYMBOL_TYPES:
            for node in candidates:
                if node.type == preferred:
                    return node
        return candidates[0]

    def _resolve(self, symbol: Node | str) -> Node | None:
        if isinstance(symbol, Node):
            return symbol
        return self.resolve_symbol(symbol)

    def _related_nodes(
        self,
        symbol: Node | str,
        edge_type: str,
        direction: str,
        k: int | None = None,
    ) -> List[Node]:
        target = self._resolve(symbol)
        if target is None:
            return []
        edges = []
        if direction == "in":
            edges = [edge for edge in self._edges_by_dst.get(target.id, []) if edge.type == edge_type]
            nodes = [self._node_by_id.get(edge.src) for edge in edges]
        else:
            edges = [edge for edge in self._edges_by_src.get(target.id, []) if edge.type == edge_type]
            nodes = [self._node_by_id.get(edge.dst) for edge in edges]
        filtered = [node for node in nodes if node is not None]
        unique = _unique_nodes(filtered)
        ordered = _sort_nodes(unique)
        if k is not None:
            return ordered[:k]
        return ordered


def _unique_nodes(nodes: Iterable[Node]) -> List[Node]:
    seen: set[str] = set()
    result: List[Node] = []
    for node in nodes:
        if node.id in seen:
            continue
        seen.add(node.id)
        result.append(node)
    return result


def _sort_nodes(nodes: Iterable[Node]) -> List[Node]:
    return sorted(
        nodes,
        key=lambda node: (
            node.properties.get("qualname") or node.properties.get("name") or node.id
        ),
    )


def _count_types(items: Iterable, attr: str = "type") -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        value = getattr(item, attr, None)
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _top_counts(counts: dict[str, int], top_n: int) -> list[dict[str, int]]:
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"type": key, "count": value} for key, value in ordered[: max(top_n, 0)]]


def _node_path(node: Node) -> str | None:
    if node.provenance and node.provenance.source_id:
        return str(node.provenance.source_id)
    path = node.properties.get("path")
    return str(path) if path else None
