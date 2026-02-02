from __future__ import annotations

from typing import Iterable, List

from kglib.core.models import Node
from kglib.vector.base import Embedder, VectorStore


class NodeVectorIndexer:
    def __init__(self, vector_store: VectorStore, embedder: Embedder) -> None:
        self._vector_store = vector_store
        self._embedder = embedder

    def index_nodes(self, nodes: Iterable[Node], text_fields: List[str] | None = None) -> int:
        fields = text_fields or ["name", "title", "description", "text", "doc", "snippet"]
        nodes_list = list(nodes)
        texts = [self._node_text(node, fields) for node in nodes_list]
        vectors = self._embedder.embed(texts)
        if len(vectors) != len(nodes_list):
            raise ValueError("Embedder returned mismatched number of vectors")
        for node, vector in zip(nodes_list, vectors):
            payload = {
                "node_id": node.id,
                "type": node.type,
                "source_id": node.provenance.source_id if node.provenance else None,
            }
            self._vector_store.upsert(node.id, vector, payload)
        return len(nodes_list)

    @staticmethod
    def _node_text(node: Node, fields: List[str]) -> str:
        parts: List[str] = []
        for field in fields:
            value = node.properties.get(field)
            if value:
                parts.append(str(value))
        if not parts:
            parts.append(node.id)
        return " ".join(parts)
