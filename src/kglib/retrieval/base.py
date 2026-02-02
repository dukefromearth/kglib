from __future__ import annotations

from typing import Protocol

from kglib.core.models import RetrievalResult


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 10, strategy: str | None = None) -> RetrievalResult: ...
