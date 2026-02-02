from __future__ import annotations

from typing import Protocol


class VectorStore(Protocol):
    def upsert(self, id: str, vector: list[float], metadata: dict) -> None: ...

    def query(self, vector: list[float], k: int, filters: dict | None = None) -> list[dict]: ...

    def delete(self, id: str) -> None: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...
