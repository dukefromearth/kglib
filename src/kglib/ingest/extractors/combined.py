from __future__ import annotations

from typing import List

from kglib.core.models import DocumentChunk, ExtractionResult
from kglib.ingest.extractors.base import Extractor


class CombinedExtractor:
    def __init__(self, extractors: List[Extractor]) -> None:
        self._extractors = extractors

    def extract(self, chunks: list[DocumentChunk]) -> ExtractionResult:
        combined = ExtractionResult()
        for extractor in self._extractors:
            result = extractor.extract(chunks)
            combined.entities.extend(result.entities)
            combined.relations.extend(result.relations)
        return combined
