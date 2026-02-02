from __future__ import annotations

from typing import Protocol

from kglib.core.models import DocumentChunk, ExtractionResult


class Extractor(Protocol):
    def extract(self, chunks: list[DocumentChunk]) -> ExtractionResult: ...
