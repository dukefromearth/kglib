from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from kglib.ingest.code_ast import DEFAULT_EXCLUDE_DIRS

META_FILENAME = "repo_graph_subgraph_and_reverse_deps.json"
FORMAT_VERSION = "kglib.repo_graph.subgraph_and_reverse_deps.v1"
_SOURCE_EXTENSIONS = {
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
}

# These fields are useful for navigation but tend to be huge / noisy for LLM context.
_DROP_NODE_PROPERTY_KEYS = {"snippet", "doc", "text"}


@dataclass(frozen=True)
class MaterializeConfig:
    output_filename: str = META_FILENAME
    top_n: int = 25
    pretty: bool = True


def discover_scope_roots(
    repo_root: Path,
    *,
    include_hidden: bool = False,
    exclude_dirs: Sequence[str] = tuple(sorted(DEFAULT_EXCLUDE_DIRS)),
) -> List[str]:
    """Discover reasonable 'component roots' where we should write subgraph files.

    - Python packages: directories containing __init__.py
    - JS/TS packages: directories containing package.json

    Returns POSIX-style relative paths.
    """
    repo_root = Path(repo_root)
    excluded = set(exclude_dirs)
    scopes: set[str] = set()

    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if not include_hidden and any(part.startswith(".") for part in path.parts):
            continue
        if any(part in excluded for part in path.parts):
            continue
        if path.name == "__init__.py" or path.name == "package.json":
            rel_dir = path.parent.relative_to(repo_root).as_posix()
            scopes.add(rel_dir)

    # Fallback for repos that only have a root package.json / no __init__.py.
    # Prefer common source roots to avoid a single huge scope at repo root.
    if not scopes or scopes == {"."}:
        scopes.update(_fallback_source_scopes(repo_root, include_hidden, excluded))

    # If we have more specific scopes, drop '.' to avoid writing a huge root file.
    if "." in scopes and len(scopes) > 1:
        scopes.remove(".")

    return sorted(scopes)


def _fallback_source_scopes(repo_root: Path, include_hidden: bool, excluded: set[str]) -> set[str]:
    candidates = {"src", "lib", "packages", "apps"}
    found: set[str] = set()
    for base_name in candidates:
        base = repo_root / base_name
        if not base.is_dir():
            continue
        if _dir_has_sources(base, include_hidden, excluded):
            found.add(base_name)
        for child in base.iterdir():
            if not child.is_dir():
                continue
            if not include_hidden and child.name.startswith("."):
                continue
            if child.name in excluded:
                continue
            if _dir_has_sources(child, include_hidden, excluded):
                found.add(f"{base_name}/{child.name}")
    return found


def _dir_has_sources(path: Path, include_hidden: bool, excluded: set[str]) -> bool:
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        if not include_hidden and any(part.startswith(".") for part in item.parts):
            continue
        if any(part in excluded for part in item.parts):
            continue
        if item.suffix.lower() in _SOURCE_EXTENSIONS:
            return True
    return False


def normalize_scopes(scopes: Iterable[str]) -> List[str]:
    result: list[str] = []
    for raw in scopes:
        s = (raw or "").strip().replace("\\", "/")
        if not s:
            continue
        if s in {".", "./", "/"}:
            result.append(".")
            continue
        # Remove trailing slashes and './' noise.
        s = s.lstrip("./").rstrip("/")
        if not s:
            continue
        result.append(s)
    # Longest-first makes prefix matching fast (first match wins).
    return sorted(set(result), key=len, reverse=True)


def _node_path(node: Dict[str, Any]) -> Optional[str]:
    prov = node.get("provenance") or {}
    path = prov.get("source_id") or (node.get("properties") or {}).get("path")
    return str(path) if path else None


def _scope_for_path(path: str, scopes_longest_first: Sequence[str]) -> Optional[str]:
    for scope in scopes_longest_first:
        if scope == ".":
            return scope
        if path == scope or path.startswith(f"{scope}/"):
            return scope
    return None


def _sanitize_node(node: Dict[str, Any]) -> Dict[str, Any]:
    props = dict(node.get("properties") or {})

    for key in list(props.keys()):
        if key in _DROP_NODE_PROPERTY_KEYS:
            props.pop(key, None)

    # Trim any huge strings defensively.
    for key, value in list(props.items()):
        if isinstance(value, str) and len(value) > 1000:
            props[key] = value[:1000]

    return {
        "id": node.get("id"),
        "type": node.get("type"),
        "properties": props,
        "provenance": node.get("provenance"),
    }


def _sanitize_edge(edge: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": edge.get("id"),
        "src": edge.get("src"),
        "dst": edge.get("dst"),
        "type": edge.get("type"),
        "properties": edge.get("properties") or {},
        "provenance": edge.get("provenance"),
    }


def _build_qualname_index(nodes: Iterable[Dict[str, Any]]) -> Dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for node in nodes:
        props = node.get("properties") or {}
        qual = props.get("qualname")
        if not qual:
            continue
        qual = str(qual)
        keys = [qual]
        if qual.startswith("src."):
            keys.append(qual[len("src.") :])
        for key in keys:
            index.setdefault(key, set()).add(str(node.get("id")))
    return index


def _resolve_import_target(
    dst: str,
    *,
    qual_index: Dict[str, set[str]],
    node_by_id: Dict[str, Dict[str, Any]],
) -> str | None:
    # Exact match first.
    cands = qual_index.get(dst)
    if cands and len(cands) == 1:
        return next(iter(cands))

    # Then try prefix matches (e.g. `pkg.mod.Symbol` -> `pkg.mod`).
    parts = dst.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        cands = qual_index.get(prefix)
        if not cands:
            continue
        if len(cands) == 1:
            return next(iter(cands))
        # Prefer the unique Module if the prefix is ambiguous.
        module_ids = [cid for cid in cands if node_by_id.get(cid, {}).get("type") == "Module"]
        if len(module_ids) == 1:
            return module_ids[0]

    return None


def _count_types(items: Iterable[Dict[str, Any]], key: str = "type") -> Dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        value = item.get(key)
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_digest(parts: Iterable[str]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass
class _ReverseDepsBucket:
    # Path -> summary payload.
    by_file: Dict[str, Dict[str, Any]]
    total: int = 0

    def add(self, path: str, payload: Dict[str, Any]) -> None:
        entry = self.by_file.setdefault(path, {"path": path, "count": 0, "items": []})
        entry["count"] += 1
        entry["items"].append(payload)
        self.total += 1

    def summarize(self, top_n: int) -> Dict[str, Any]:
        items = list(self.by_file.values())
        items.sort(key=lambda x: (-int(x.get("count", 0)), str(x.get("path", ""))))
        # Keep the top_n entries, and truncate per-entry items to avoid runaway file sizes.
        out_items = []
        for item in items[: max(0, top_n)]:
            out_items.append(
                {
                    "path": item.get("path"),
                    "count": item.get("count"),
                    "items": list(item.get("items") or [])[: max(10, top_n)],
                }
            )
        return {"total": self.total, "by_file": out_items}


@dataclass
class RepoGraphSubgraphIndex:
    scopes: List[str]
    repo_sha: str | None

    node_by_id: Dict[str, Dict[str, Any]]
    node_scope: Dict[str, str]

    sanitized_node_by_id: Dict[str, Dict[str, Any]]

    scope_node_ids: Dict[str, List[str]]
    scope_edges: Dict[str, List[Dict[str, Any]]]

    reverse_imports: Dict[str, _ReverseDepsBucket]
    reverse_calls: Dict[str, _ReverseDepsBucket]
    forward_imports: Dict[str, _ReverseDepsBucket]
    forward_calls: Dict[str, _ReverseDepsBucket]

    reverse_import_edge_ids: Dict[str, set[str]]
    reverse_call_edge_ids: Dict[str, set[str]]

    digest_by_scope: Dict[str, str]


def build_subgraph_index(
    graph: Dict[str, Any],
    *,
    scopes: Sequence[str],
    repo_sha: str | None = None,
) -> RepoGraphSubgraphIndex:
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])

    scopes_norm = normalize_scopes(scopes)

    node_by_id = {str(n.get("id")): n for n in nodes if n.get("id")}
    sanitized_node_by_id = {nid: _sanitize_node(node) for nid, node in node_by_id.items()}

    # Assign each node to its most-specific scope based on its source path.
    node_scope: dict[str, str] = {}
    scope_node_ids: dict[str, list[str]] = {scope: [] for scope in scopes_norm}

    for node_id, node in node_by_id.items():
        path = _node_path(node)
        if not path:
            continue
        scope = _scope_for_path(path, scopes_norm)
        if not scope:
            continue
        node_scope[node_id] = scope
        scope_node_ids.setdefault(scope, []).append(node_id)

    # Partition edges by the scope of their src node.
    scope_edges: dict[str, list[dict]] = {scope: [] for scope in scopes_norm}
    for edge in edges:
        src = edge.get("src")
        if not src:
            continue
        src_scope = node_scope.get(str(src))
        if not src_scope:
            continue
        scope_edges.setdefault(src_scope, []).append(_sanitize_edge(edge))

    # Cross-scope deps.
    reverse_imports: dict[str, _ReverseDepsBucket] = {scope: _ReverseDepsBucket(by_file={}) for scope in scopes_norm}
    reverse_calls: dict[str, _ReverseDepsBucket] = {scope: _ReverseDepsBucket(by_file={}) for scope in scopes_norm}
    forward_imports: dict[str, _ReverseDepsBucket] = {scope: _ReverseDepsBucket(by_file={}) for scope in scopes_norm}
    forward_calls: dict[str, _ReverseDepsBucket] = {scope: _ReverseDepsBucket(by_file={}) for scope in scopes_norm}

    reverse_import_edge_ids: dict[str, set[str]] = {scope: set() for scope in scopes_norm}
    reverse_call_edge_ids: dict[str, set[str]] = {scope: set() for scope in scopes_norm}

    qual_index = _build_qualname_index(nodes)

    for edge in edges:
        et = edge.get("type")
        if et not in {"IMPORTS", "CALLS"}:
            continue

        src = str(edge.get("src") or "")
        if not src:
            continue
        src_scope = node_scope.get(src)
        if not src_scope:
            continue

        edge_id = str(edge.get("id") or "")

        if et == "CALLS":
            dst_id = str(edge.get("dst") or "")
            if not dst_id:
                continue
            dst_scope = node_scope.get(dst_id)
            if not dst_scope or dst_scope == src_scope:
                continue

            src_node = node_by_id.get(src) or {}
            dst_node = node_by_id.get(dst_id) or {}
            src_path = _node_path(src_node) or src
            payload = {
                "edge_id": edge.get("id"),
                "caller": {
                    "id": src,
                    "qualname": (src_node.get("properties") or {}).get("qualname"),
                    "path": _node_path(src_node),
                },
                "callee": {
                    "id": dst_id,
                    "qualname": (dst_node.get("properties") or {}).get("qualname"),
                    "path": _node_path(dst_node),
                },
            }

            forward_calls.setdefault(src_scope, _ReverseDepsBucket(by_file={})).add(str(src_path), payload)
            reverse_calls.setdefault(dst_scope, _ReverseDepsBucket(by_file={})).add(str(src_path), payload)
            if edge_id:
                reverse_call_edge_ids.setdefault(dst_scope, set()).add(edge_id)
            continue

        # IMPORTS
        dst_str = str(edge.get("dst") or "")
        if not dst_str:
            continue

        resolved = _resolve_import_target(dst_str, qual_index=qual_index, node_by_id=node_by_id)
        if not resolved:
            continue
        dst_scope = node_scope.get(resolved)
        if not dst_scope or dst_scope == src_scope:
            continue

        src_node = node_by_id.get(src) or {}
        dst_node = node_by_id.get(resolved) or {}
        src_path = _node_path(src_node) or src
        payload = {
            "edge_id": edge.get("id"),
            "importer": {
                "id": src,
                "qualname": (src_node.get("properties") or {}).get("qualname"),
                "path": _node_path(src_node),
            },
            "target": {
                "raw": dst_str,
                "resolved_id": resolved,
                "resolved_qualname": (dst_node.get("properties") or {}).get("qualname"),
                "resolved_path": _node_path(dst_node),
            },
        }

        forward_imports.setdefault(src_scope, _ReverseDepsBucket(by_file={})).add(str(src_path), payload)
        reverse_imports.setdefault(dst_scope, _ReverseDepsBucket(by_file={})).add(str(src_path), payload)
        if edge_id:
            reverse_import_edge_ids.setdefault(dst_scope, set()).add(edge_id)

    # Digest per scope is computed from stable ids so we can cheaply detect changes in watch mode.
    digest_by_scope: dict[str, str] = {}
    for scope in scopes_norm:
        parts: list[str] = []
        parts.extend(sorted(scope_node_ids.get(scope, [])))
        parts.extend(sorted(str(e.get("id")) for e in scope_edges.get(scope, []) if e.get("id")))
        parts.extend(sorted(reverse_import_edge_ids.get(scope, set())))
        parts.extend(sorted(reverse_call_edge_ids.get(scope, set())))
        digest_by_scope[scope] = _stable_digest(parts)

    return RepoGraphSubgraphIndex(
        scopes=scopes_norm,
        repo_sha=repo_sha,
        node_by_id=node_by_id,
        node_scope=node_scope,
        sanitized_node_by_id=sanitized_node_by_id,
        scope_node_ids=scope_node_ids,
        scope_edges=scope_edges,
        reverse_imports=reverse_imports,
        reverse_calls=reverse_calls,
        forward_imports=forward_imports,
        forward_calls=forward_calls,
        reverse_import_edge_ids=reverse_import_edge_ids,
        reverse_call_edge_ids=reverse_call_edge_ids,
        digest_by_scope=digest_by_scope,
    )


def build_subgraph_file(
    graph: Dict[str, Any],
    *,
    scope_root: str,
    scopes: Sequence[str] | None = None,
    top_n: int = 25,
    repo_sha: str | None = None,
) -> Dict[str, Any]:
    """Build a subgraph+reverse-deps view for a given scope_root.

    If `scopes` is provided, nodes/edges are partitioned across scopes (deepest scope wins),
    and this function returns the view for `scope_root`.

    If `scopes` is omitted, this function returns the recursive view for `scope_root`.
    """
    scope_root_norm = normalize_scopes([scope_root])
    if not scope_root_norm:
        raise ValueError(f"Invalid scope_root: {scope_root!r}")
    scope_root_norm = scope_root_norm[0]
    scopes_norm = normalize_scopes(scopes or [scope_root_norm])

    index = build_subgraph_index(graph, scopes=scopes_norm, repo_sha=repo_sha)
    return build_subgraph_file_from_index(index, scope_root=scope_root_norm, top_n=top_n)


def build_subgraph_file_from_index(
    index: RepoGraphSubgraphIndex,
    *,
    scope_root: str,
    top_n: int,
) -> Dict[str, Any]:
    scope_root_norm = normalize_scopes([scope_root])
    if not scope_root_norm:
        raise ValueError(f"Invalid scope_root: {scope_root!r}")
    scope_root_norm = scope_root_norm[0]

    local_node_ids = index.scope_node_ids.get(scope_root_norm, [])
    local_nodes = [index.sanitized_node_by_id[nid] for nid in sorted(local_node_ids)]
    local_edges = list(index.scope_edges.get(scope_root_norm, []))

    rev_imports = index.reverse_imports.get(scope_root_norm, _ReverseDepsBucket(by_file={}))
    rev_calls = index.reverse_calls.get(scope_root_norm, _ReverseDepsBucket(by_file={}))
    fwd_imports = index.forward_imports.get(scope_root_norm, _ReverseDepsBucket(by_file={}))
    fwd_calls = index.forward_calls.get(scope_root_norm, _ReverseDepsBucket(by_file={}))

    payload = {
        "format": FORMAT_VERSION,
        "generated_at": _now_iso(),
        "repo_sha": index.repo_sha,
        "scope_root": scope_root_norm,
        "digest": index.digest_by_scope.get(scope_root_norm),
        "partitioning": {
            "assignment": "deepest_scope_wins",
            "node_scope": "by provenance.source_id/path prefix match",
            "edge_scope": "by src node scope",
            "scopes_count": len(index.scopes),
        },
        "summary": {
            "nodes": len(local_nodes),
            "edges": len(local_edges),
            "node_types": _count_types(local_nodes),
            "edge_types": _count_types(local_edges),
            "reverse_deps": {
                "imports": rev_imports.total,
                "calls": rev_calls.total,
            },
            "forward_deps": {
                "imports": fwd_imports.total,
                "calls": fwd_calls.total,
            },
        },
        "graph": {"nodes": local_nodes, "edges": local_edges},
        "reverse_deps": {
            "imports": rev_imports.summarize(top_n),
            "calls": rev_calls.summarize(top_n),
        },
        "forward_deps": {
            "imports": fwd_imports.summarize(top_n),
            "calls": fwd_calls.summarize(top_n),
        },
        "notes": {
            "imports_resolution": (
                "IMPORTS edges store dst as a string (module/symbol). Resolution is best-effort: exact qualname "
                "match, `src.` prefix stripping, then longest-prefix fallback."
            )
        },
    }
    return payload


def write_subgraph_file(
    repo_root: Path,
    *,
    scope_root: str,
    payload: Dict[str, Any],
    output_filename: str = META_FILENAME,
    pretty: bool = True,
) -> Path:
    repo_root = Path(repo_root)
    out_dir = repo_root / scope_root
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_filename

    if pretty:
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    else:
        out_path.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True))

    return out_path


def materialize_subgraph_files(
    *,
    repo_root: Path,
    graph_json_path: Path,
    scopes: Sequence[str] | None = None,
    config: MaterializeConfig | None = None,
    watch: bool = False,
    poll_interval_s: float = 0.5,
) -> List[Path]:
    cfg = config or MaterializeConfig()
    repo_root = Path(repo_root)
    graph_json_path = Path(graph_json_path)

    def load_graph() -> tuple[dict, dict]:
        data = json.loads(graph_json_path.read_text())
        graph = data.get("graph") if isinstance(data, dict) and "graph" in data else data
        header = data if isinstance(data, dict) else {}
        return header, graph

    scopes_norm = normalize_scopes(scopes) if scopes else []
    if not scopes_norm:
        scopes_norm = normalize_scopes(discover_scope_roots(repo_root))
    if not scopes_norm:
        raise ValueError(
            "No scope roots found. Pass --scopes explicitly or add __init__.py/package.json in the repo."
        )

    written: list[Path] = []
    last_mtime: float | None = None
    last_digest: dict[str, str] = {}

    while True:
        try:
            mtime = graph_json_path.stat().st_mtime
        except OSError:
            mtime = None

        if watch and last_mtime is not None and mtime is not None and mtime == last_mtime:
            time.sleep(max(0.1, poll_interval_s))
            continue

        header, graph = load_graph()
        repo_sha = header.get("repo_sha") if isinstance(header, dict) else None

        index = build_subgraph_index(graph, scopes=scopes_norm, repo_sha=repo_sha)

        updated: list[Path] = []
        next_digest: dict[str, str] = {}
        for scope in sorted(scopes_norm):
            digest = index.digest_by_scope.get(scope) or ""
            next_digest[scope] = digest
            if watch and last_digest.get(scope) == digest:
                continue
            payload = build_subgraph_file_from_index(index, scope_root=scope, top_n=cfg.top_n)
            updated.append(
                write_subgraph_file(
                    repo_root,
                    scope_root=scope,
                    payload=payload,
                    output_filename=cfg.output_filename,
                    pretty=cfg.pretty,
                )
            )

        written = updated
        last_digest = next_digest
        last_mtime = mtime

        if not watch:
            break

        time.sleep(max(0.1, poll_interval_s))

    return written
