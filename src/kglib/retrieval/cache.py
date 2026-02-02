from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from time import time
from typing import Dict, Generic, Hashable, Iterable, List, Tuple, TypeVar

from kglib.core.models import Edge, Node
from kglib.vector.base import Embedder

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(frozen=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    size: int
    max_entries: int


class LRUCache(Generic[K, V]):
    def __init__(self, max_entries: int = 1024, ttl_seconds: float | None = None) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[K, Tuple[V, float]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: K) -> V | None:
        item = self._store.get(key)
        if item is None:
            self._misses += 1
            return None
        value, timestamp = item
        if self._ttl_seconds is not None and time() - timestamp > self._ttl_seconds:
            self._store.pop(key, None)
            self._misses += 1
            return None
        self._store.move_to_end(key)
        self._hits += 1
        return value

    def set(self, key: K, value: V) -> None:
        if key in self._store:
            self._store[key] = (value, time())
            self._store.move_to_end(key)
            return
        self._store[key] = (value, time())
        if len(self._store) > self._max_entries:
            self._store.popitem(last=False)
            self._evictions += 1

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        return len(self._store)

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            size=len(self._store),
            max_entries=self._max_entries,
        )


class CachedEmbedder(Embedder):
    def __init__(
        self,
        base: Embedder,
        cache: LRUCache[str, List[float]] | None = None,
        namespace: str | None = None,
    ) -> None:
        self._base = base
        self._cache = cache or LRUCache(max_entries=1024)
        self._namespace = namespace
        self._last_stats: Dict[str, int] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        hits = 0
        misses = 0

        for idx, text in enumerate(texts):
            key = _embed_key(self._namespace, text)
            cached = self._cache.get(key)
            if cached is None:
                misses += 1
                missing_texts.append(text)
                missing_indices.append(idx)
                continue
            hits += 1
            vectors[idx] = cached

        if missing_texts:
            new_vectors = self._base.embed(missing_texts)
            for idx, text, vector in zip(missing_indices, missing_texts, new_vectors):
                vectors[idx] = vector
                self._cache.set(_embed_key(self._namespace, text), vector)

        self._last_stats = {
            "hits": hits,
            "misses": misses,
            "size": self._cache.size(),
        }
        return [vec if vec is not None else [] for vec in vectors]

    def last_stats(self) -> Dict[str, int]:
        return dict(self._last_stats)

    def cache_stats(self) -> CacheStats:
        return self._cache.stats()


class SubgraphCache:
    def __init__(
        self,
        cache: LRUCache[Tuple[str, int, Tuple[str, ...]], Tuple[List[Node], List[Edge]]] | None = None,
        namespace: str | None = None,
    ) -> None:
        self._cache = cache or LRUCache(max_entries=256)
        self._namespace = namespace or "default"
        self._last_stats: Dict[str, int | bool] = {}

    def get(self, node_ids: Iterable[str], depth: int) -> Tuple[List[Node], List[Edge]] | None:
        key = _subgraph_key(self._namespace, node_ids, depth)
        cached = self._cache.get(key)
        self._last_stats = {"hit": cached is not None, "size": self._cache.size()}
        return cached

    def set(self, node_ids: Iterable[str], depth: int, nodes: List[Node], edges: List[Edge]) -> None:
        key = _subgraph_key(self._namespace, node_ids, depth)
        self._cache.set(key, (nodes, edges))

    def last_stats(self) -> Dict[str, int | bool]:
        return dict(self._last_stats)

    def cache_stats(self) -> CacheStats:
        return self._cache.stats()


def _embed_key(namespace: str | None, text: str) -> str:
    if namespace:
        return f"{namespace}:{text}"
    return text


def _subgraph_key(namespace: str, node_ids: Iterable[str], depth: int) -> Tuple[str, int, Tuple[str, ...]]:
    return (namespace, depth, tuple(sorted(node_ids)))
