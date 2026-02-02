from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


class SimpleCosineReranker:
    """Lightweight reranker using cosine similarity on concatenated title+snippet.

    This avoids an extra cross-encoder model while improving precision modestly.
    """

    def __init__(self, embed_fn) -> None:
        self._embed = embed_fn

    def rerank(self, query: str, candidates: Sequence[Tuple[str, str]]) -> List[Tuple[str, float]]:
        # candidates: list of (id, text)
        if not candidates:
            return []
        texts = [c[1] for c in candidates]
        vecs = np.array(self._embed(texts), dtype=np.float32)
        q_vec = np.array(self._embed([query])[0], dtype=np.float32)
        sims = np.dot(vecs, q_vec) / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q_vec) + 1e-9)
        order = np.argsort(-sims)
        return [(candidates[i][0], float(sims[i])) for i in order]
