from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Sequence

from kglib.repo.graph import DEFAULT_SYMBOL_TYPES

FORMAT_VERSION = "kglib.repo_graph.outline.v1"
DEFAULT_OUTPUT_FILENAME = "repo_graph_outline.json"

_SYMBOL_TYPES = tuple(t for t in DEFAULT_SYMBOL_TYPES if t != "Module")

_EDGE_WEIGHTS = {
    "CALLS": 3,
    "IMPORTS": 2,
    "DEFINES": 1,
    "TESTED_BY": 1,
    "EXAMPLE_OF": 1,
    "DOCUMENTS": 1,
}

_LOW_SIGNAL_PREFIXES = ("tests/", "examples/", "docs/", "knowledge_docs/")


@dataclass(frozen=True)
class OutlineConfig:
    output_filename: str = DEFAULT_OUTPUT_FILENAME
    max_bytes: int = 120_000
    max_groups: int = 40
    max_files_per_group: int = 20
    max_symbols_per_file: int = 20
    max_group_imports: int = 12
    max_group_calls: int = 12
    max_entry_points: int = 12
    pretty: bool = False


@dataclass
class _SymbolRecord:
    name: str
    kind: str
    score: int


@dataclass
class _FileRecord:
    path: str
    module: str | None = None
    symbols: list[_SymbolRecord] = field(default_factory=list)
    score: int = 0
    bucket: int = 0


@dataclass
class _GroupRecord:
    id: str
    files: list[_FileRecord] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)
    score: int = 0
    bucket: int = 99


@dataclass
class _OutlineCaps:
    groups: int
    files: int
    symbols: int
    imports: int
    calls: int
    entry_points: int

    def can_shrink(self) -> bool:
        return any(
            value > minimum
            for value, minimum in (
                (self.symbols, 0),
                (self.files, 1),
                (self.imports, 0),
                (self.calls, 0),
                (self.groups, 1),
                (self.entry_points, 0),
            )
        )


def build_repo_outline(
    graph: Dict[str, Any],
    *,
    config: OutlineConfig | None = None,
) -> Dict[str, Any]:
    cfg = config or OutlineConfig()
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])

    node_by_id = {str(node.get("id")): node for node in nodes if node.get("id")}
    node_path: dict[str, str] = {}
    node_degree: dict[str, int] = {node_id: 0 for node_id in node_by_id}

    for node_id, node in node_by_id.items():
        path = _node_path(node)
        if path:
            node_path[node_id] = path

    for edge in edges:
        weight = _EDGE_WEIGHTS.get(edge.get("type"), 1)
        src = str(edge.get("src") or "")
        dst = str(edge.get("dst") or "")
        if src in node_degree:
            node_degree[src] += weight
        if dst in node_degree:
            node_degree[dst] += weight

    qual_index = _build_qualname_index(node_by_id.values())

    files: dict[str, _FileRecord] = {}
    for node_id, node in node_by_id.items():
        node_type = node.get("type")
        if node_type not in DEFAULT_SYMBOL_TYPES:
            continue
        path = node_path.get(node_id)
        if not path:
            continue
        record = files.get(path)
        if record is None:
            record = _FileRecord(path=path, bucket=_path_bucket(path))
            files[path] = record
        if node_type == "Module":
            record.module = record.module or _module_name(node)
            continue
        if node_type not in _SYMBOL_TYPES:
            continue
        name = _symbol_name(node)
        record.symbols.append(
            _SymbolRecord(name=name, kind=str(node_type), score=node_degree.get(node_id, 0))
        )
        record.score += node_degree.get(node_id, 0)

    for record in files.values():
        if record.symbols:
            record.score += len(record.symbols)

    groups = _group_files(files)
    if not groups:
        return {"format": FORMAT_VERSION, "groups": []}

    node_group = _node_group_index(node_path)
    _populate_group_deps(groups, edges, node_group, qual_index, node_by_id)

    entry_points = _entry_points(node_by_id, node_path, node_degree)

    groups_sorted = sorted(
        groups.values(), key=lambda g: (g.bucket, -g.score, g.id)
    )

    caps = _OutlineCaps(
        groups=min(cfg.max_groups, len(groups_sorted)),
        files=cfg.max_files_per_group,
        symbols=cfg.max_symbols_per_file,
        imports=cfg.max_group_imports,
        calls=cfg.max_group_calls,
        entry_points=cfg.max_entry_points,
    )

    payload = _render_outline(groups_sorted, entry_points, caps)
    payload = _apply_budget(payload, groups_sorted, entry_points, caps, cfg)
    return payload


def write_repo_outline(
    repo_root: Path,
    *,
    payload: Dict[str, Any],
    output_filename: str = DEFAULT_OUTPUT_FILENAME,
    pretty: bool = False,
) -> Path:
    repo_root = Path(repo_root)
    out_path = repo_root / output_filename
    if pretty:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path


def materialize_repo_outline(
    *,
    graph_json_path: Path,
    repo_root: Path,
    config: OutlineConfig | None = None,
) -> Path:
    cfg = config or OutlineConfig()
    graph_json_path = Path(graph_json_path)
    data = json.loads(graph_json_path.read_text(encoding="utf-8"))
    graph = data.get("graph") if isinstance(data, dict) and "graph" in data else data
    payload = build_repo_outline(graph, config=cfg)
    return write_repo_outline(
        repo_root,
        payload=payload,
        output_filename=cfg.output_filename,
        pretty=cfg.pretty,
    )


def _apply_budget(
    payload: Dict[str, Any],
    groups_sorted: Sequence[_GroupRecord],
    entry_points: Sequence[Dict[str, str]],
    caps: _OutlineCaps,
    cfg: OutlineConfig,
) -> Dict[str, Any]:
    if cfg.max_bytes <= 0:
        return payload

    size = _payload_size(payload, pretty=cfg.pretty)
    if size <= cfg.max_bytes:
        return payload

    last_size = size
    steps = 0
    max_steps = max(
        200,
        caps.symbols
        + max(0, caps.files - 1)
        + caps.imports
        + caps.calls
        + max(0, caps.groups - 1)
        + caps.entry_points,
    )
    while size > cfg.max_bytes and caps.can_shrink() and steps < max_steps:
        if caps.symbols > 0:
            caps.symbols -= 1
        elif caps.files > 1:
            caps.files -= 1
        elif caps.imports > 0:
            caps.imports -= 1
        elif caps.calls > 0:
            caps.calls -= 1
        elif caps.groups > 1:
            caps.groups -= 1
        elif caps.entry_points > 0:
            caps.entry_points -= 1
        else:
            break

        payload = _render_outline(groups_sorted, entry_points, caps)
        size = _payload_size(payload, pretty=cfg.pretty)
        if size >= last_size:
            break
        last_size = size
        steps += 1

    return payload


def _render_outline(
    groups_sorted: Sequence[_GroupRecord],
    entry_points: Sequence[Dict[str, str]],
    caps: _OutlineCaps,
) -> Dict[str, Any]:
    groups_out: list[dict[str, Any]] = []

    for group in groups_sorted[: max(0, caps.groups)]:
        files_out: list[dict[str, Any]] = []
        files_sorted = sorted(
            group.files, key=lambda f: (f.bucket, -f.score, f.path)
        )
        for record in files_sorted[: max(0, caps.files)]:
            symbols_sorted = sorted(
                record.symbols, key=lambda s: (-s.score, s.kind, s.name)
            )
            symbols_out = [
                {"kind": sym.kind, "name": sym.name}
                for sym in symbols_sorted[: max(0, caps.symbols)]
                if sym.name
            ]
            file_payload: dict[str, Any] = {"path": record.path}
            if record.module:
                file_payload["module"] = record.module
            if symbols_out:
                file_payload["symbols"] = symbols_out
            if len(file_payload) > 1:
                files_out.append(file_payload)
        if not files_out:
            continue
        group_payload: dict[str, Any] = {"id": group.id, "files": files_out}
        imports = sorted(group.imports)
        calls = sorted(group.calls)
        if imports:
            group_payload["imports"] = imports[: max(0, caps.imports)]
        if calls:
            group_payload["calls"] = calls[: max(0, caps.calls)]
        groups_out.append(group_payload)

    payload: dict[str, Any] = {"format": FORMAT_VERSION, "groups": groups_out}
    if entry_points and caps.entry_points > 0:
        payload["entry_points"] = list(entry_points[: max(0, caps.entry_points)])
    return payload


def _payload_size(payload: Dict[str, Any], *, pretty: bool) -> int:
    if pretty:
        return len(json.dumps(payload, indent=2))
    return len(json.dumps(payload, separators=(",", ":")))


def _node_path(node: Dict[str, Any]) -> Optional[str]:
    prov = node.get("provenance") or {}
    path = prov.get("source_id") or (node.get("properties") or {}).get("path")
    return str(path) if path else None


def _module_name(node: Dict[str, Any]) -> str:
    props = node.get("properties") or {}
    return str(props.get("qualname") or props.get("name") or node.get("id"))


def _symbol_name(node: Dict[str, Any]) -> str:
    props = node.get("properties") or {}
    if node.get("type") in {"Method", "Function"} and props.get("qualname"):
        return str(props.get("qualname"))
    return str(props.get("name") or props.get("qualname") or node.get("id"))


def _path_bucket(path: str) -> int:
    if path.startswith(_LOW_SIGNAL_PREFIXES):
        return 3
    if path.startswith(("src/", "lib/")):
        return 0
    if path.startswith(("packages/", "apps/")):
        return 1
    return 2


def _group_for_path(path: str) -> str:
    parent = PurePosixPath(path).parent
    parts = parent.parts
    if not parts:
        return "."
    root = parts[0]
    if root in {"src", "lib"}:
        depth = min(3, len(parts))
        return "/".join(parts[:depth])
    if root in {"packages", "apps"}:
        depth = min(2, len(parts))
        return "/".join(parts[:depth])
    depth = min(2, len(parts))
    return "/".join(parts[:depth])


def _group_files(files: dict[str, _FileRecord]) -> dict[str, _GroupRecord]:
    groups: dict[str, _GroupRecord] = {}
    for record in files.values():
        group_id = _group_for_path(record.path)
        group = groups.get(group_id)
        if group is None:
            group = _GroupRecord(id=group_id)
            groups[group_id] = group
        group.files.append(record)
        group.score += record.score
        group.bucket = min(group.bucket, record.bucket)
    return groups


def _build_qualname_index(nodes: Iterable[Dict[str, Any]]) -> Dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for node in nodes:
        props = node.get("properties") or {}
        qual = props.get("qualname") or props.get("name")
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
    if not dst:
        return None
    if dst in node_by_id:
        return dst

    cands = qual_index.get(dst)
    if cands and len(cands) == 1:
        return next(iter(cands))

    parts = dst.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        cands = qual_index.get(prefix)
        if not cands:
            continue
        if len(cands) == 1:
            return next(iter(cands))
        module_ids = [cid for cid in cands if node_by_id.get(cid, {}).get("type") == "Module"]
        if len(module_ids) == 1:
            return module_ids[0]
    return None


def _node_group_index(node_path: Dict[str, str]) -> Dict[str, str]:
    return {node_id: _group_for_path(path) for node_id, path in node_path.items()}


def _populate_group_deps(
    groups: dict[str, _GroupRecord],
    edges: Sequence[Dict[str, Any]],
    node_group: Dict[str, str],
    qual_index: Dict[str, set[str]],
    node_by_id: Dict[str, Dict[str, Any]],
) -> None:
    for edge in edges:
        etype = edge.get("type")
        if etype not in {"IMPORTS", "CALLS"}:
            continue
        src = str(edge.get("src") or "")
        if not src:
            continue
        src_group = node_group.get(src)
        if not src_group:
            continue
        dst_group: str | None = None
        if etype == "CALLS":
            dst = str(edge.get("dst") or "")
            if dst:
                dst_group = node_group.get(dst)
        else:
            dst_str = str(edge.get("dst") or "")
            resolved = _resolve_import_target(dst_str, qual_index=qual_index, node_by_id=node_by_id)
            if resolved:
                dst_group = node_group.get(resolved)
        if not dst_group or dst_group == src_group:
            continue
        group = groups.get(src_group)
        if not group:
            continue
        if etype == "CALLS":
            group.calls.add(dst_group)
        else:
            group.imports.add(dst_group)


def _entry_points(
    node_by_id: Dict[str, Dict[str, Any]],
    node_path: Dict[str, str],
    node_degree: Dict[str, int],
) -> List[Dict[str, str]]:
    modules: list[tuple[int, str, str]] = []
    for node_id, node in node_by_id.items():
        if node.get("type") != "Module":
            continue
        path = node_path.get(node_id)
        if not path:
            continue
        score = node_degree.get(node_id, 0)
        modules.append((score, path, _module_name(node)))
    modules.sort(key=lambda item: (-item[0], item[1]))
    return [{"path": path, "module": module} for _score, path, module in modules]
