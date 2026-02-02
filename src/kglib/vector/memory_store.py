from __future__ import annotations

import math
from typing import Dict, List

from kglib.vector.base import VectorStore


class InMemoryVectorStore(VectorStore):
    def __init__(self, metric: str = "cosine", normalize: bool = True) -> None:
        if metric not in {"cosine", "dot"}:
            raise ValueError(f"Unsupported metric: {metric}")
        self._metric = metric
        self._normalize = normalize
        self._vectors: Dict[str, List[float]] = {}
        self._metadata: Dict[str, dict] = {}
        self._dim: int | None = None

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        vec = list(vector)
        self._ensure_dim(vec)
        if self._metric == "cosine" and self._normalize:
            vec = _normalize(vec)
        self._vectors[id] = vec
        self._metadata[id] = metadata

    def query(self, vector: list[float], k: int, filters: dict | None = None) -> List[dict]:
        if not self._vectors:
            return []
        q = list(vector)
        self._ensure_dim(q)
        if self._metric == "cosine" and self._normalize:
            q = _normalize(q)
        results: List[dict] = []
        q_norm = _l2_norm(q) if self._metric == "cosine" and not self._normalize else 1.0
        for node_id, vec in self._vectors.items():
            payload = self._metadata.get(node_id, {})
            if filters and not all(payload.get(key) == value for key, value in filters.items()):
                continue
            score = _dot(q, vec)
            if self._metric == "cosine" and not self._normalize:
                v_norm = _l2_norm(vec)
                denom = (q_norm * v_norm) or 1.0
                score = score / denom
            results.append({"id": node_id, "score": float(score), "payload": payload})
        results.sort(key=lambda item: item["score"], reverse=True)
        if k and len(results) > k:
            results = results[:k]
        return results

    def delete(self, id: str) -> None:
        self._vectors.pop(id, None)
        self._metadata.pop(id, None)

    def _ensure_dim(self, vector: list[float]) -> None:
        if self._dim is None:
            self._dim = len(vector)
            return
        if len(vector) != self._dim:
            raise ValueError(f"Vector dimension mismatch: expected {self._dim}, got {len(vector)}")


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _normalize(vec: list[float]) -> list[float]:
    norm = _l2_norm(vec)
    if norm == 0:
        return vec
    return [v / norm for v in vec]
