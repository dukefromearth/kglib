from __future__ import annotations

from pathlib import Path
from typing import List

from kglib.core.models import DocumentChunk
from kglib.ingest.parsers.utils import base_chunk_metadata, merge_chunk_metadata


class UnstructuredParser:
    def __init__(self) -> None:
        try:
            from unstructured.partition.auto import partition  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "unstructured is required. Install with: pip install 'kglib[parsing]'"
            ) from exc
        self._partition = partition

    def parse(self, path: str | Path) -> List[DocumentChunk]:
        elements = self._partition(filename=str(path))
        chunks: List[DocumentChunk] = []
        for idx, el in enumerate(elements):
            text = getattr(el, "text", None) or str(el)
            metadata = getattr(el, "metadata", {}) or {}
            base = base_chunk_metadata(path, parser=self.__class__.__name__)
            merged = merge_chunk_metadata(base, metadata if isinstance(metadata, dict) else {"raw": metadata})
            merged.setdefault("chunk_id", f"{Path(path).stem}-{idx}")
            chunks.append(
                DocumentChunk(
                    id=f"{Path(path).stem}-{idx}",
                    text=text,
                    metadata=merged,
                )
            )
        return chunks
