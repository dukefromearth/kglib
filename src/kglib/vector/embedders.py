from __future__ import annotations

from typing import List

from kglib.llm.clients import EmbeddingsClient, OllamaClient, OpenAICompatClient
from kglib.vector.base import Embedder


class SentenceTransformersEmbedder(Embedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required. Install with: pip install 'kglib[embeddings]'"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]


class OllamaEmbedder(Embedder):
    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        endpoint_policy: object | None = None,
    ) -> None:
        self._client = OllamaClient(model=model, base_url=base_url, endpoint_policy=endpoint_policy)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self._client.embed(texts)


class OpenAICompatEmbedder(Embedder):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "local",
        endpoint_policy: object | None = None,
    ) -> None:
        self._client = OpenAICompatClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            endpoint_policy=endpoint_policy,
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self._client.embed(texts)
