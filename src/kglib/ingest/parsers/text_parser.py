from __future__ import annotations

from pathlib import Path
from typing import List

from kglib.core.models import DocumentChunk
from kglib.ingest.parsers.utils import base_chunk_metadata, merge_chunk_metadata


class PlainTextParser:
    """Single-chunk parser for plain text files (fast, dependency-free)."""

    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            return []
        chunk_id = f"{Path(path).stem}-0"
        metadata = merge_chunk_metadata(
            base_chunk_metadata(path, parser=self.__class__.__name__),
            {
                "chunk_id": chunk_id,
                "line_start": 1,
                "line_end": text.count("\n") + 1,
            },
        )
        return [DocumentChunk(id=chunk_id, text=text, metadata=metadata)]
