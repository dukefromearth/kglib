from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np


@dataclass
class EmbeddingCacheMeta:
    embedder: str
    model: str
    dim: int
    repo_sha: str | None = None
    source_hash: str | None = None
    fields_hash: str | None = None


class EmbeddingCache:
    """Simple NPZ-based embedding cache keyed by embedder+model.

    Stores ids (list[str]) and vectors (float32 matrix).
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(self.path.suffix + ".meta.json")

    def save(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        embedder: str,
        model: str,
        repo_sha: str | None = None,
        source_hash: str | None = None,
        fields_hash: str | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, ids=np.array(ids), vectors=vectors.astype(np.float32))
        meta = EmbeddingCacheMeta(
            embedder=embedder,
            model=model,
            dim=vectors.shape[1],
            repo_sha=repo_sha,
            source_hash=source_hash,
            fields_hash=fields_hash,
        )
        self.meta_path.write_text(json.dumps(meta.__dict__, indent=2))

    def load(self) -> tuple[List[str], np.ndarray, EmbeddingCacheMeta] | None:
        if not self.path.exists() or not self.meta_path.exists():
            return None
        data = np.load(self.path, allow_pickle=True)
        ids = data["ids"].tolist()
        vecs = data["vectors"].astype(np.float32)
        meta_dict = json.loads(self.meta_path.read_text())
        meta = EmbeddingCacheMeta(**meta_dict)
        return ids, vecs, meta
