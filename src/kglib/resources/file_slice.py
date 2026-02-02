from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileSlice:
    path: str
    start_line: int
    end_line: int
    text: str
    truncated: bool
    bytes_read: int
    line_count: int

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "text": self.text,
            "truncated": self.truncated,
            "bytes_read": self.bytes_read,
            "line_count": self.line_count,
        }


@dataclass(frozen=True)
class FileSliceRequest:
    repo_root: Path
    rel_path: str
    start_line: int | None = None
    end_line: int | None = None
    max_lines: int = 200
    max_bytes: int = 20_000
    allow_extensions: tuple[str, ...] | None = None


def read_file_slice(request: FileSliceRequest) -> FileSlice:
    root = request.repo_root.resolve()
    target = (root / request.rel_path).resolve()
    if not _is_relative_to(target, root):
        raise ValueError("Path traversal detected")
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(request.rel_path)
    if request.allow_extensions is not None and request.allow_extensions:
        if target.suffix not in request.allow_extensions:
            raise ValueError("File extension not allowed")

    start, end = _normalize_span(request.start_line, request.end_line, request.max_lines)
    text_lines: list[str] = []
    bytes_read = 0
    truncated = False

    last_lineno = start - 1
    with target.open("r", encoding="utf-8", errors="ignore") as handle:
        for lineno, line in enumerate(handle, start=1):
            if lineno < start:
                continue
            if lineno > end:
                break
            text_lines.append(line.rstrip("\n"))
            last_lineno = lineno
            bytes_read += len(line.encode("utf-8", errors="ignore"))
            if request.max_bytes and bytes_read > request.max_bytes:
                truncated = True
                break

    if text_lines and last_lineno < end:
        end = last_lineno

    return FileSlice(
        path=request.rel_path,
        start_line=start,
        end_line=end,
        text="\n".join(text_lines),
        truncated=truncated,
        bytes_read=bytes_read,
        line_count=len(text_lines),
    )


def parse_line_span(span: str) -> tuple[int | None, int | None]:
    text = (span or "").strip()
    if not text:
        return None, None
    if "-" not in text:
        value = int(text)
        return value, value
    parts = text.split("-", maxsplit=1)
    start = int(parts[0]) if parts[0].strip() else None
    end = int(parts[1]) if parts[1].strip() else None
    return start, end


def _normalize_span(
    start: int | None,
    end: int | None,
    max_lines: int,
) -> tuple[int, int]:
    start_line = start if start and start > 0 else 1
    if end is None or end < start_line:
        end_line = start_line + max_lines - 1
    else:
        end_line = end
    if max_lines and end_line - start_line + 1 > max_lines:
        end_line = start_line + max_lines - 1
    return start_line, end_line


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True
