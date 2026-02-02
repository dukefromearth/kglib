from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any


def base_chunk_metadata(path: str | Path, parser: str | None = None) -> dict[str, Any]:
    p = Path(path)
    content_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    metadata: dict[str, Any] = {
        "source_id": str(p),
        "content_type": content_type,
    }
    if parser:
        metadata["parser"] = parser
    return metadata


def merge_chunk_metadata(base: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(base)
    if extra:
        merged.update({key: value for key, value in extra.items() if value is not None})
    if not merged.get("source_id"):
        merged["source_id"] = base.get("source_id")
    return merged
