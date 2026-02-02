from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from hashlib import sha256
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from kglib.resources.file_slice import FileSlice, FileSliceRequest, parse_line_span, read_file_slice


@dataclass(frozen=True)
class RepoResourceConfig:
    max_lines: int = 200
    max_bytes: int = 20_000
    max_entries: int = 500
    allow_extensions: tuple[str, ...] | None = None
    allow_paths: tuple[str, ...] | None = None
    deny_paths: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RepoProvenance:
    repo_root: str
    revision: str | None
    generated_at: str

    def to_dict(self) -> dict:
        return {
            "repo_root": self.repo_root,
            "revision": self.revision,
            "generated_at": self.generated_at,
        }


@dataclass(frozen=True)
class RepoResource:
    uri: str
    rel_path: str
    slice: FileSlice
    provenance: RepoProvenance

    def to_dict(self) -> dict:
        return {
            "uri": self.uri,
            "path": self.rel_path,
            "slice": self.slice.to_dict(),
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class RepoSnapshotEntry:
    path: str
    size: int
    mtime: str
    sha256: str | None = None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "size": self.size,
            "mtime": self.mtime,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class RepoSnapshot:
    uri: str
    entries: list[RepoSnapshotEntry]
    total_entries: int
    truncated: bool
    provenance: RepoProvenance
    filters: dict

    def to_dict(self) -> dict:
        return {
            "uri": self.uri,
            "entries": [entry.to_dict() for entry in self.entries],
            "total_entries": self.total_entries,
            "truncated": self.truncated,
            "filters": self.filters,
            "provenance": self.provenance.to_dict(),
        }


def read_repo_resource(
    uri: str,
    repo_root: Path,
    config: RepoResourceConfig | None = None,
) -> RepoResource:
    cfg = config or RepoResourceConfig()
    rel_path, start_line, end_line = parse_repo_uri(uri)
    rel_path = _normalize_rel_path(rel_path)
    if not rel_path:
        raise ValueError("Empty repo resource path")
    if not _is_path_allowed(rel_path, cfg.allow_paths, cfg.deny_paths):
        raise ValueError("Path not allowed by policy")
    request = FileSliceRequest(
        repo_root=repo_root,
        rel_path=rel_path,
        start_line=start_line,
        end_line=end_line,
        max_lines=cfg.max_lines,
        max_bytes=cfg.max_bytes,
        allow_extensions=cfg.allow_extensions,
    )
    result = read_file_slice(request)
    provenance = _build_repo_provenance(repo_root)
    return RepoResource(uri=uri, rel_path=rel_path, slice=result, provenance=provenance)


def read_repo_snapshot(
    uri: str,
    repo_root: Path,
    config: RepoResourceConfig | None = None,
) -> RepoSnapshot:
    cfg = config or RepoResourceConfig()
    snapshot = parse_snapshot_uri(uri)
    prefix = _normalize_rel_path(snapshot.prefix) if snapshot.prefix else None
    pattern = snapshot.pattern
    limit = snapshot.limit if snapshot.limit is not None else cfg.max_entries
    if limit <= 0:
        raise ValueError("Snapshot limit must be > 0")

    entries: list[RepoSnapshotEntry] = []
    truncated = False
    total_entries = 0

    for file_path in _iter_repo_files(repo_root):
        rel_path = _normalize_rel_path(file_path.relative_to(repo_root).as_posix())
        if prefix and not rel_path.startswith(prefix):
            continue
        if pattern and not fnmatch(rel_path, pattern):
            continue
        if not _is_path_allowed(rel_path, cfg.allow_paths, cfg.deny_paths):
            continue
        if cfg.allow_extensions and file_path.suffix not in cfg.allow_extensions:
            continue

        total_entries += 1
        if len(entries) >= limit:
            truncated = True
            continue
        entry = RepoSnapshotEntry(
            path=rel_path,
            size=file_path.stat().st_size,
            mtime=_isoformat(file_path.stat().st_mtime),
            sha256=_hash_file(file_path) if snapshot.include_hash else None,
        )
        entries.append(entry)

    provenance = _build_repo_provenance(repo_root)
    filters = {
        "prefix": prefix,
        "pattern": pattern,
        "limit": limit,
        "hash": snapshot.include_hash,
    }
    return RepoSnapshot(
        uri=uri,
        entries=entries,
        total_entries=total_entries,
        truncated=truncated,
        provenance=provenance,
        filters=filters,
    )


def parse_repo_uri(uri: str) -> tuple[str, int | None, int | None]:
    parsed = urlparse(uri)
    if parsed.scheme != "repo":
        raise ValueError("Unsupported URI scheme")
    raw_path = f"{parsed.netloc}{parsed.path}"
    rel_path = raw_path.lstrip("/")

    query = parse_qs(parsed.query)
    span = _first(query, "span")
    start_line = _maybe_int(_first(query, "start"))
    end_line = _maybe_int(_first(query, "end"))

    if span:
        start_line, end_line = parse_line_span(span)
    elif start_line is None and end_line is None and parsed.fragment:
        start_line, end_line = _parse_fragment(parsed.fragment)

    return rel_path, start_line, end_line


@dataclass(frozen=True)
class RepoSnapshotRequest:
    prefix: str | None
    pattern: str | None
    limit: int | None
    include_hash: bool


def parse_snapshot_uri(uri: str) -> RepoSnapshotRequest:
    parsed = urlparse(uri)
    if parsed.scheme != "repo":
        raise ValueError("Unsupported URI scheme")
    raw_path = f"{parsed.netloc}{parsed.path}"
    rel_path = raw_path.lstrip("/")
    if not rel_path:
        raise ValueError("Snapshot URI must include path")
    head = rel_path.split("/", maxsplit=1)[0]
    if head != "snapshot":
        raise ValueError("Unsupported snapshot URI")

    query = parse_qs(parsed.query)
    prefix = _first(query, "prefix")
    pattern = _first(query, "pattern")
    limit = _maybe_int(_first(query, "limit"))
    include_hash = _coerce_bool(_first(query, "hash"))
    return RepoSnapshotRequest(
        prefix=prefix,
        pattern=pattern,
        limit=limit,
        include_hash=include_hash,
    )


def _parse_fragment(fragment: str) -> tuple[int | None, int | None]:
    frag = fragment.strip()
    if frag.lower().startswith("l"):
        frag = frag[1:]
    frag = frag.replace("L", "").replace("l", "")
    return parse_line_span(frag)


def _first(params: dict, key: str) -> Optional[str]:
    values = params.get(key)
    if not values:
        return None
    return values[0]


def _maybe_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return int(text)


def _normalize_rel_path(path: str) -> str:
    cleaned = path.replace("\\", "/").lstrip("/")
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]
    return cleaned


def _is_path_allowed(
    rel_path: str,
    allow_paths: tuple[str, ...] | None,
    deny_paths: tuple[str, ...] | None,
) -> bool:
    if deny_paths:
        for pattern in deny_paths:
            if fnmatch(rel_path, pattern):
                return False
    if allow_paths:
        for pattern in allow_paths:
            if fnmatch(rel_path, pattern):
                return True
        return False
    return True


def _build_repo_provenance(repo_root: Path) -> RepoProvenance:
    root = repo_root.resolve()
    return RepoProvenance(
        repo_root=str(root),
        revision=_git_revision(root),
        generated_at=_isoformat(datetime.now(timezone.utc)),
    )


def _git_revision(repo_root: Path) -> str | None:
    git_dir = repo_root / ".git"
    if not git_dir.exists():
        return None
    if git_dir.is_file():
        text = git_dir.read_text(encoding="utf-8", errors="ignore").strip()
        if text.startswith("gitdir:"):
            rel = text.split("gitdir:", maxsplit=1)[1].strip()
            git_dir = (repo_root / rel).resolve()
        else:
            return None
    head = git_dir / "HEAD"
    if not head.exists():
        return None
    content = head.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return None
    if content.startswith("ref:"):
        ref = content.split("ref:", maxsplit=1)[1].strip()
        ref_path = git_dir / ref
        if ref_path.exists():
            return ref_path.read_text(encoding="utf-8", errors="ignore").strip() or None
        packed = git_dir / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line or line.startswith(("#", "^")):
                    continue
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
        return None
    return content


def _isoformat(value) -> str:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return datetime.now(timezone.utc).isoformat()


def _hash_file(path: Path, chunk_size: int = 1024 * 256) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _iter_repo_files(repo_root: Path):
    root = repo_root.resolve()
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def _coerce_bool(value: Optional[str]) -> bool:
    if value is None:
        return False
    text = value.strip().lower()
    return text in {"1", "true", "yes", "y", "on"}
