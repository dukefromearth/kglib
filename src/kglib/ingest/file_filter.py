from __future__ import annotations

from pathlib import Path
from typing import Iterable


def normalize_extensions(values: Iterable[str]) -> tuple[str, ...]:
    exts: set[str] = set()
    for value in values:
        text = value.strip().lower()
        if not text:
            continue
        if not text.startswith("."):
            text = f".{text}"
        exts.add(text)
    return tuple(sorted(exts))


def parse_extension_list(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        return None
    return normalize_extensions(parts)


def iter_ingest_files(
    root: Path,
    *,
    include_exts: tuple[str, ...] | None = None,
    exclude_exts: tuple[str, ...] | None = None,
    include_hidden: bool = False,
    max_file_bytes: int | None = None,
) -> Iterable[Path]:
    if root.is_file():
        if _should_include(root, include_exts, exclude_exts, include_hidden, max_file_bytes):
            yield root
        return

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if _should_include(path, include_exts, exclude_exts, include_hidden, max_file_bytes):
            yield path


def _should_include(
    path: Path,
    include_exts: tuple[str, ...] | None,
    exclude_exts: tuple[str, ...] | None,
    include_hidden: bool,
    max_file_bytes: int | None,
) -> bool:
    if not include_hidden and any(part.startswith(".") for part in path.parts):
        return False
    suffix = path.suffix.lower()
    if include_exts and suffix not in include_exts:
        return False
    if exclude_exts and suffix in exclude_exts:
        return False
    if max_file_bytes is not None:
        try:
            if path.stat().st_size > max_file_bytes:
                return False
        except OSError:
            return False
    return True
