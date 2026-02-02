from __future__ import annotations

from typing import Dict, List, Optional
import json
from pathlib import Path

from kglib.vector.base import VectorStore


class FaissVectorStore(VectorStore):
    def __init__(self, vector_size: int) -> None:
        try:
            import faiss  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "faiss-cpu is required. Install with: pip install 'kglib[vector-faiss]'"
            ) from exc
        self._faiss = faiss
        try:
            import numpy as np  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("numpy is required for faiss. Install with: pip install numpy") from exc
        self._np = np
        self._index = faiss.IndexFlatIP(vector_size)
        self._id_to_idx: Dict[str, int] = {}
        self._idx_to_id: List[str] = []
        self._metadata: Dict[str, dict] = {}
        self._vector_size = vector_size

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        if id in self._id_to_idx:
            # For simplicity, we rebuild; for production use an IDMap.
            raise NotImplementedError("FaissVectorStore does not support update in-place")
        if len(vector) != self._vector_size:
            raise ValueError("Vector size does not match index dimension")
        self._id_to_idx[id] = len(self._idx_to_id)
        self._idx_to_id.append(id)
        self._metadata[id] = metadata
        vec = self._np.asarray(vector, dtype="float32").reshape(1, -1)
        self._index.add(vec)

    def query(self, vector: list[float], k: int, filters: dict | None = None) -> List[dict]:
        vec = self._np.asarray(vector, dtype="float32").reshape(1, -1)
        distances, idxs = self._index.search(vec, k)
        results: List[dict] = []
        for score, idx in zip(distances[0], idxs[0]):
            if idx < 0:
                continue
            id_val: Optional[str] = None
            if 0 <= idx < len(self._idx_to_id):
                id_val = self._idx_to_id[idx]
            if id_val is None:
                continue
            payload = self._metadata.get(id_val, {})
            if filters:
                if not all(payload.get(key) == value for key, value in filters.items()):
                    continue
            results.append({"id": id_val, "score": float(score), "payload": payload})
        return results

    def delete(self, id: str) -> None:
        raise NotImplementedError("FaissVectorStore does not support delete in this minimal implementation")

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        self._faiss.write_index(self._index, str(index_path))
        meta = {
            "id_to_idx": self._id_to_idx,
            "idx_to_id": self._idx_to_id,
            "metadata": self._metadata,
            "vector_size": self._vector_size,
        }
        Path(meta_path).write_text(json.dumps(meta))

    @classmethod
    def load(cls, index_path: str | Path, meta_path: str | Path) -> "FaissVectorStore":
        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("faiss-cpu and numpy are required to load index") from exc
        meta = json.loads(Path(meta_path).read_text())
        vector_size = meta.get("vector_size")
        if isinstance(vector_size, str):
            try:
                vector_size = int(vector_size)
            except ValueError as exc:
                raise ValueError("Invalid vector_size in metadata") from exc
        if not isinstance(vector_size, int) or vector_size <= 0:
            raise ValueError("Invalid vector_size in metadata")
        obj = cls(vector_size=vector_size)
        obj._id_to_idx = meta.get("id_to_idx", {})
        obj._idx_to_id = meta.get("idx_to_id", [])
        obj._metadata = meta.get("metadata", {})
        obj._index = faiss.read_index(str(index_path))
        obj._faiss = faiss
        obj._np = np
        return obj
