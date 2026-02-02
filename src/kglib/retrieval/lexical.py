from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Protocol, Sequence, Tuple

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.base import Retriever
from kglib.store.base import GraphStore

LexicalHit = Tuple[str, float]


class LexicalIndex(Protocol):
    def search(self, query: str, k: int = 10) -> Sequence[LexicalHit]: ...

    def get_node(self, node_id: str) -> Node | None: ...


DEFAULT_TEXT_FIELDS = (
    "name",
    "title",
    "description",
    "doc",
    "text",
    "snippet",
    "qualname",
    "path",
    "signature",
)


def default_tokenizer(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_]+", text.lower())


def _coerce_text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value if item is not None)
    return None


def _node_text(node: Node, fields: Sequence[str]) -> str:
    parts: List[str] = []
    for field in fields:
        value = _coerce_text(node.properties.get(field))
        if value:
            parts.append(value)
    if not parts:
        parts.append(node.id)
    return " ".join(parts)


class BM25Index(LexicalIndex):
    def __init__(
        self,
        nodes: Iterable[Node],
        text_fields: Sequence[str] | None = None,
        tokenizer: Callable[[str], List[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._nodes: Dict[str, Node] = {node.id: node for node in nodes}
        self._text_fields = text_fields or DEFAULT_TEXT_FIELDS
        self._tokenizer = tokenizer or default_tokenizer
        self._k1 = k1
        self._b = b
        self._doc_len: Dict[str, int] = {}
        self._postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self._idf: Dict[str, float] = {}
        self._avg_dl = 0.0
        self._build()

    def _build(self) -> None:
        df: Dict[str, int] = defaultdict(int)
        total_len = 0
        for node_id, node in self._nodes.items():
            text = _node_text(node, self._text_fields)
            tokens = self._tokenizer(text)
            if not tokens:
                continue
            total_len += len(tokens)
            self._doc_len[node_id] = len(tokens)
            tf: Dict[str, int] = defaultdict(int)
            for token in tokens:
                tf[token] += 1
            for term, freq in tf.items():
                self._postings[term].append((node_id, freq))
                df[term] += 1
        doc_count = len(self._doc_len)
        if doc_count == 0:
            self._avg_dl = 0.0
            self._idf = {}
            return
        self._avg_dl = total_len / doc_count
        for term, freq in df.items():
            self._idf[term] = math.log((doc_count - freq + 0.5) / (freq + 0.5) + 1)

    def search(self, query: str, k: int = 10) -> Sequence[LexicalHit]:
        if not query or not self._doc_len or self._avg_dl == 0:
            return []
        tokens = self._tokenizer(query)
        if not tokens:
            return []
        scores: Dict[str, float] = defaultdict(float)
        for term in set(tokens):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf.get(term, 0.0)
            for doc_id, tf in postings:
                doc_len = self._doc_len[doc_id]
                denom = tf + self._k1 * (1 - self._b + self._b * (doc_len / self._avg_dl))
                scores[doc_id] += idf * (tf * (self._k1 + 1)) / denom
        if not scores:
            return []
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        return ordered

    def get_node(self, node_id: str) -> Node | None:
        return self._nodes.get(node_id)


class BM25Retriever(Retriever):
    def __init__(self, graph_store: GraphStore | None, index: LexicalIndex, depth: int = 1) -> None:
        self._graph_store = graph_store
        self._index = index
        self._depth = depth

    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult:
        hits = self._index.search(query, k=k)
        node_ids = [node_id for node_id, _score in hits]
        score_map = {node_id: float(score) for node_id, score in hits}
        if self._graph_store is None:
            nodes = [self._index.get_node(node_id) for node_id in node_ids]
            nodes = [node for node in nodes if node is not None]
            return RetrievalResult(
                nodes=nodes,
                edges=[],
                citations=[n.provenance for n in nodes if n.provenance],
                metadata={"scores": score_map, "strategy": "bm25"},
            )
        graph_items = self._graph_store.subgraph(node_ids, depth=self._depth) if node_ids else []
        nodes = [item for item in graph_items if isinstance(item, Node)]
        edges: List[Edge] = [item for item in graph_items if isinstance(item, Edge)]
        return RetrievalResult(
            nodes=nodes,
            edges=edges,
            citations=[n.provenance for n in nodes if n.provenance],
            metadata={"scores": score_map, "strategy": "bm25"},
        )
