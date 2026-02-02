from __future__ import annotations

from typing import List

from kglib.vector.base import VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(self, collection: str, url: str = "http://localhost:6333") -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "qdrant-client is required. Install with: pip install 'kglib[vector-qdrant]'"
            ) from exc
        self._models = models
        self._client = QdrantClient(url=url)
        self._collection = collection
        self._initialized = False

    def ensure_collection(self, vector_size: int) -> None:
        if self._initialized:
            return
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=self._models.VectorParams(size=vector_size, distance=self._models.Distance.COSINE),
            )
        self._initialized = True

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        self.ensure_collection(len(vector))
        self._client.upsert(
            collection_name=self._collection,
            points=[self._models.PointStruct(id=id, vector=vector, payload=metadata)],
        )

    def query(self, vector: list[float], k: int, filters: dict | None = None) -> List[dict]:
        qfilter = None
        if filters:
            qfilter = self._models.Filter(
                must=[self._models.FieldCondition(key=key, match=self._models.MatchValue(value=value)) for key, value in filters.items()]
            )
        results = self._client.search(
            collection_name=self._collection,
            query_vector=vector,
            limit=k,
            query_filter=qfilter,
        )
        return [{"id": r.id, "score": r.score, "payload": r.payload} for r in results]

    def delete(self, id: str) -> None:
        self._client.delete(
            collection_name=self._collection,
            points_selector=self._models.PointIdsList(points=[id]),
        )
