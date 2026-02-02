from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from kglib.ingest.repo_ingest import RepoIngestConfig

FORMAT_VERSION = "kglib.repo_graph.minimap.v1"
DEFAULT_OUTPUT_FILENAME = "repo_graph_minimap.json"

_LOW_SIGNAL_PREFIXES = ("tests/", "examples/", "docs/", "knowledge_docs/")


@dataclass(frozen=True)
class MinimapConfig:
    output_filename: str = DEFAULT_OUTPUT_FILENAME
    max_bytes: int = 200_000
    max_groups: int | None = None
    max_files_per_group: int | None = None
    max_import_groups_per_file: int = 20
    max_call_groups_per_file: int = 20
    pretty: bool = False


@dataclass
class _MinimapCaps:
    groups: int
    files_per_group: int
    imports_per_file: int
    calls_per_file: int

    def can_shrink(self) -> bool:
        return any(
            value > minimum
            for value, minimum in (
                (self.calls_per_file, 0),
                (self.imports_per_file, 0),
                (self.files_per_group, 1),
                (self.groups, 1),
            )
        )


def build_repo_minimap(graph: Dict[str, Any], *, config: MinimapConfig | None = None) -> Dict[str, Any]:
    """Build a minimal repo minimap from a repo graph.

    The minimap is intentionally sparse:
    - file inventory (paths)
    - per-file cross-group deps via IMPORTS and CALLS (group ids are path prefixes)

    Empty fields are omitted to keep the output compact and context-friendly.
    """
    cfg = config or MinimapConfig()
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])

    node_by_id = {str(node.get("id")): node for node in nodes if node.get("id")}
    node_path: dict[str, str] = {}
    for node_id, node in node_by_id.items():
        path = _node_path(node)
        if path:
            node_path[node_id] = path

    # Prefer explicit Module nodes as the "file inventory", but fall back to any node paths.
    file_paths = sorted({_node_path(n) for n in nodes if n.get("type") == "Module" and _node_path(n)})
    if not file_paths:
        file_paths = sorted(set(node_path.values()))

    file_group = {path: _group_for_path(path) for path in file_paths}
    files_by_group: dict[str, list[str]] = {}
    for path, group_id in file_group.items():
        files_by_group.setdefault(group_id, []).append(path)

    qual_index = _build_qualname_index(nodes)

    import_counts: dict[str, dict[str, int]] = {path: {} for path in file_paths}
    call_counts: dict[str, dict[str, int]] = {path: {} for path in file_paths}

    for edge in edges:
        etype = edge.get("type")
        if etype not in {"IMPORTS", "CALLS"}:
            continue
        src_id = str(edge.get("src") or "")
        src_path = node_path.get(src_id)
        if not src_path:
            continue
        # Make sure we don't drop legitimate files just because they're missing Module nodes.
        if src_path not in file_group:
            file_group[src_path] = _group_for_path(src_path)
            files_by_group.setdefault(file_group[src_path], []).append(src_path)
            import_counts.setdefault(src_path, {})
            call_counts.setdefault(src_path, {})

        src_group = file_group.get(src_path)
        if not src_group:
            continue

        if etype == "CALLS":
            dst_id = str(edge.get("dst") or "")
            dst_path = node_path.get(dst_id)
            if not dst_path:
                continue
            dst_group = _group_for_path(dst_path)
            if dst_group and dst_group != src_group:
                call_counts[src_path][dst_group] = call_counts[src_path].get(dst_group, 0) + 1
            continue

        # IMPORTS
        dst_str = str(edge.get("dst") or "")
        resolved = _resolve_import_target(dst_str, qual_index=qual_index, node_by_id=node_by_id)
        if not resolved:
            continue
        dst_path = node_path.get(resolved)
        if not dst_path:
            continue
        dst_group = _group_for_path(dst_path)
        if dst_group and dst_group != src_group:
            import_counts[src_path][dst_group] = import_counts[src_path].get(dst_group, 0) + 1

    # Scores let us keep higher-signal items when we need to prune to max_bytes.
    group_scores: dict[str, int] = {}
    file_scores: dict[str, int] = {}
    for path in set(import_counts) | set(call_counts):
        score = 2 * sum(import_counts.get(path, {}).values()) + 3 * sum(call_counts.get(path, {}).values())
        file_scores[path] = score
        group = file_group.get(path) or _group_for_path(path)
        group_scores[group] = group_scores.get(group, 0) + score

    groups_sorted = sorted(
        files_by_group.keys(),
        key=lambda gid: (_group_bucket(gid), -group_scores.get(gid, 0), gid),
    )

    max_groups = cfg.max_groups if cfg.max_groups is not None else len(groups_sorted)
    max_files_per_group = (
        cfg.max_files_per_group
        if cfg.max_files_per_group is not None
        else max((len(files_by_group.get(gid, [])) for gid in groups_sorted), default=1)
    )
    caps = _MinimapCaps(
        groups=max(1, min(max_groups, len(groups_sorted) or 1)),
        files_per_group=max(1, max_files_per_group),
        imports_per_file=max(0, cfg.max_import_groups_per_file),
        calls_per_file=max(0, cfg.max_call_groups_per_file),
    )

    payload = _render_minimap(
        groups_sorted,
        files_by_group=files_by_group,
        file_scores=file_scores,
        import_counts=import_counts,
        call_counts=call_counts,
        caps=caps,
    )
    payload = _apply_budget(
        payload,
        groups_sorted,
        files_by_group=files_by_group,
        file_scores=file_scores,
        import_counts=import_counts,
        call_counts=call_counts,
        caps=caps,
        cfg=cfg,
    )
    return payload


def materialize_repo_minimap(
    *,
    repo_root: Path,
    graph_json_path: Path | None = None,
    config: MinimapConfig | None = None,
    ingest_config: RepoIngestConfig | None = None,
) -> Path:
    """Materialize a repo minimap JSON file.

    If graph_json_path is provided, builds from that. Otherwise ingests the repo in-memory and builds from it.
    """
    cfg = config or MinimapConfig()
    repo_root = Path(repo_root)

    if graph_json_path is None:
        from kglib.ingest.code_ast import DEFAULT_EXCLUDE_DIRS
        from kglib.ingest.repo_ingest import RepoIngestConfig, RepoIngestor
        from kglib.store.memory_store import InMemoryGraphStore

        store = InMemoryGraphStore()
        ingest_cfg = ingest_config or RepoIngestConfig(
            include_markdown=False,
            link_docs=False,
            include_doc_chunks=False,
            exclude_dirs=tuple(sorted(DEFAULT_EXCLUDE_DIRS)),
        )
        RepoIngestor(repo_root, graph_store=store, config=ingest_cfg).ingest()
        graph = store.dump()
    else:
        data = json.loads(Path(graph_json_path).read_text(encoding="utf-8"))
        graph = data.get("graph") if isinstance(data, dict) and "graph" in data else data

    payload = build_repo_minimap(graph, config=cfg)
    out_path = repo_root / cfg.output_filename
    if cfg.pretty:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path


def _apply_budget(
    payload: Dict[str, Any],
    groups_sorted: Sequence[str],
    *,
    files_by_group: Dict[str, list[str]],
    file_scores: Dict[str, int],
    import_counts: Dict[str, dict[str, int]],
    call_counts: Dict[str, dict[str, int]],
    caps: _MinimapCaps,
    cfg: MinimapConfig,
) -> Dict[str, Any]:
    if cfg.max_bytes <= 0:
        return payload
    size = _payload_size(payload, pretty=cfg.pretty)
    if size <= cfg.max_bytes:
        return payload

    last_size = size
    steps = 0
    # Upper bound on the number of shrinking operations we might attempt.
    max_steps = max(
        200,
        caps.calls_per_file
        + caps.imports_per_file
        + max(0, caps.files_per_group - 1)
        + max(0, caps.groups - 1),
    )
    while size > cfg.max_bytes and caps.can_shrink() and steps < max_steps:
        if caps.calls_per_file > 0:
            caps.calls_per_file -= 1
        elif caps.imports_per_file > 0:
            caps.imports_per_file -= 1
        elif caps.files_per_group > 1:
            # Reduce faster for very large groups to avoid O(n) loops on huge repos.
            decrement = max(1, caps.files_per_group // 10)
            caps.files_per_group = max(1, caps.files_per_group - decrement)
        elif caps.groups > 1:
            decrement = max(1, caps.groups // 10)
            caps.groups = max(1, caps.groups - decrement)
        else:
            break

        payload = _render_minimap(
            groups_sorted,
            files_by_group=files_by_group,
            file_scores=file_scores,
            import_counts=import_counts,
            call_counts=call_counts,
            caps=caps,
        )
        size = _payload_size(payload, pretty=cfg.pretty)
        if size >= last_size:
            break
        last_size = size
        steps += 1

    return payload


def _render_minimap(
    groups_sorted: Sequence[str],
    *,
    files_by_group: Dict[str, list[str]],
    file_scores: Dict[str, int],
    import_counts: Dict[str, dict[str, int]],
    call_counts: Dict[str, dict[str, int]],
    caps: _MinimapCaps,
) -> Dict[str, Any]:
    groups_out: list[dict[str, Any]] = []

    for group_id in groups_sorted[: caps.groups]:
        files = list(files_by_group.get(group_id, []))
        # Deterministic, but keeps the most "connected" files first for scanning.
        files.sort(key=lambda p: (-file_scores.get(p, 0), p))
        file_out: list[dict[str, Any]] = []
        for path in files[: caps.files_per_group]:
            entry: dict[str, Any] = {"path": path}

            imports_sorted = sorted(
                import_counts.get(path, {}).items(), key=lambda item: (-item[1], item[0])
            )
            calls_sorted = sorted(
                call_counts.get(path, {}).items(), key=lambda item: (-item[1], item[0])
            )
            if caps.imports_per_file > 0 and imports_sorted:
                entry["imports_groups"] = [
                    gid for gid, _count in imports_sorted[: caps.imports_per_file]
                ]
            if caps.calls_per_file > 0 and calls_sorted:
                entry["calls_groups"] = [gid for gid, _count in calls_sorted[: caps.calls_per_file]]

            file_out.append(entry)

        if not file_out:
            continue
        groups_out.append({"id": group_id, "files": file_out})

    return {"format": FORMAT_VERSION, "groups": groups_out}


def _payload_size(payload: Dict[str, Any], *, pretty: bool) -> int:
    if pretty:
        return len(json.dumps(payload, indent=2))
    return len(json.dumps(payload, separators=(",", ":")))


def _node_path(node: Dict[str, Any]) -> Optional[str]:
    prov = node.get("provenance") or {}
    path = prov.get("source_id") or (node.get("properties") or {}).get("path")
    if not path:
        return None
    return str(path).replace("\\", "/").lstrip("./")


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


def _group_bucket(group_id: str) -> int:
    if group_id.startswith(_LOW_SIGNAL_PREFIXES):
        return 3
    if group_id.startswith(("src/", "lib/")):
        return 0
    if group_id.startswith(("packages/", "apps/")):
        return 1
    return 2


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
    # Exact match first (dst might already be a node id).
    if dst in node_by_id:
        return dst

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
        module_ids = [cid for cid in cands if node_by_id.get(cid, {}).get("type") == "Module"]
        if len(module_ids) == 1:
            return module_ids[0]

    return None
