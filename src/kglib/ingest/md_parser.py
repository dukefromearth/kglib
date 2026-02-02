from __future__ import annotations

import re
from pathlib import Path
from typing import List

from kglib.core.models import DocumentChunk
from kglib.ingest.parsers.utils import base_chunk_metadata, merge_chunk_metadata


class MarkdownParser:
    """Heading-aware Markdown chunker (simple, dependency-free).

    Splits by top-level and nested headings, preserving heading hierarchy in metadata.
    """

    def parse(self, path: str | Path) -> List[DocumentChunk]:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        chunks: List[DocumentChunk] = []
        current_heading: List[str] = []
        buffer: List[tuple[int, str]] = []
        chunk_idx = 0

        def flush():
            nonlocal chunk_idx, buffer
            if not buffer:
                return
            heading_str = " > ".join(current_heading) if current_heading else ""
            start_line = buffer[0][0]
            end_line = buffer[-1][0]
            body = "\n".join(line for _, line in buffer).strip()
            if not body:
                buffer = []
                return
            chunk_id = f"{Path(path).stem}-{chunk_idx}"
            metadata = merge_chunk_metadata(
                base_chunk_metadata(path, parser=self.__class__.__name__),
                {
                    "chunk_id": chunk_id,
                    "heading": heading_str,
                    "line_start": start_line,
                    "line_end": end_line,
                },
            )
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=body,
                    metadata=metadata,
                )
            )
            chunk_idx += 1
            buffer = []

        for lineno, line in enumerate(lines, start=1):
            heading_match = re.match(r"^(#{1,6})\s+(.*)$", line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if len(current_heading) >= level:
                    current_heading = current_heading[: level - 1]
                current_heading.append(title)
                continue
            buffer.append((lineno, line))
        flush()
        return [c for c in chunks if c.text]
