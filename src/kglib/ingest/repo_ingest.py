from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
from time import perf_counter

from kglib.core.models import DocumentChunk, Edge, Node, Provenance
from kglib.ingest.code_ast import (
    DEFAULT_EXCLUDE_DIRS,
    CallFileData,
    SymbolExtractor,
    collect_call_data,
    walk_python_files,
)
from kglib.ingest.code_ts import (
    DEFAULT_TYPESCRIPT_EXTENSIONS,
    TypeScriptSymbolExtractor,
    walk_typescript_files,
)
from kglib.ingest.doc_links import DocLinkConfig, link_doc_blocks
from kglib.observability.ingest import (
    IngestTelemetry,
    infer_parse_status,
    infer_parser_info,
    infer_truncated,
    infer_schema_issues,
)
from kglib.store.base import GraphStore
from kglib.store.memory_store import InMemoryGraphStore


@dataclass(frozen=True)
class RepoIngestConfig:
    include_python: bool = True
    include_typescript: bool = True
    include_markdown: bool = True
    doc_parser: str = "markdown"
    doc_parser_config: dict | None = None
    doc_extensions: tuple[str, ...] = (".md", ".markdown")
    typescript_extensions: tuple[str, ...] = DEFAULT_TYPESCRIPT_EXTENSIONS
    include_doc_chunks: bool = False
    exclude_dirs: tuple[str, ...] = tuple(sorted(DEFAULT_EXCLUDE_DIRS))
    include_hidden: bool = False
    max_file_bytes: int | None = None
    link_docs: bool = True
    doc_link_max_per_block: int = 8
    resolve_cross_file_calls: bool = True


@dataclass
class RepoIngestStats:
    python_files: int = 0
    typescript_files: int = 0
    markdown_files: int = 0
    nodes: int = 0
    edges: int = 0
    doc_blocks: int = 0
    doc_chunks: int = 0
    doc_links: int = 0
    doc_chunk_links: int = 0
    cross_file_calls: int = 0


class RepoIngestor:
    def __init__(
        self,
        repo_root: Path,
        graph_store: GraphStore | None = None,
        config: RepoIngestConfig | None = None,
        telemetry: IngestTelemetry | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.graph_store = graph_store or InMemoryGraphStore()
        self.config = config or RepoIngestConfig()
        self._symbol_extractor = SymbolExtractor(self.repo_root)
        self._ts_symbol_extractor = TypeScriptSymbolExtractor(self.repo_root)
        self._doc_parser_choice = (self.config.doc_parser or "markdown").strip().lower()
        self._doc_parser_cache: dict[str, object] = {}
        self._telemetry = telemetry

    def _get_doc_parser(self, path: Path):
        from kglib.ingest.parsers.registry import create_parser, resolve_parser_name

        parser_name = resolve_parser_name(self._doc_parser_choice, path)
        if parser_name not in self._doc_parser_cache:
            self._doc_parser_cache[parser_name] = create_parser(
                parser_name, config=self.config.doc_parser_config
            )
        return self._doc_parser_cache[parser_name]

    def ingest(self, trace_id: str | None = None) -> RepoIngestStats:
        stats = RepoIngestStats()
        symbol_nodes: List[Node] = []
        doc_nodes: List[Node] = []
        call_data: List[CallFileData] = []
        if self.config.include_python:
            for path in walk_python_files(
                self.repo_root,
                exclude_dirs=self.config.exclude_dirs,
                include_hidden=self.config.include_hidden,
            ):
                if _should_skip(path, self.config):
                    continue
                nodes, edges = self._symbol_extractor.extract_file(path)
                self.graph_store.upsert_nodes(nodes)
                self.graph_store.upsert_edges(edges)
                symbol_nodes.extend(nodes)
                stats.python_files += 1
                stats.nodes += len(nodes)
                stats.edges += len(edges)
                if self.config.resolve_cross_file_calls:
                    call_data.append(collect_call_data(path, self.repo_root))
        if self.config.include_typescript:
            for path in walk_typescript_files(
                self.repo_root,
                exclude_dirs=self.config.exclude_dirs,
                include_hidden=self.config.include_hidden,
                extensions=self.config.typescript_extensions,
            ):
                if _should_skip(path, self.config):
                    continue
                nodes, edges, ts_calls = self._ts_symbol_extractor.extract_file(
                    path,
                    collect_call_data=self.config.resolve_cross_file_calls,
                    extensions=self.config.typescript_extensions,
                )
                self.graph_store.upsert_nodes(nodes)
                self.graph_store.upsert_edges(edges)
                symbol_nodes.extend(nodes)
                stats.typescript_files += 1
                stats.nodes += len(nodes)
                stats.edges += len(edges)
                if ts_calls is not None:
                    call_data.append(ts_calls)
        if self.config.include_markdown:
            for path in _walk_doc_files(
                self.repo_root,
                extensions=self.config.doc_extensions,
                exclude_dirs=self.config.exclude_dirs,
                include_hidden=self.config.include_hidden,
            ):
                if _should_skip(path, self.config):
                    continue
                parser_impl = self._get_doc_parser(path)
                parse_start = perf_counter()
                try:
                    chunks = parser_impl.parse(path)
                except Exception as exc:
                    duration_ms = (perf_counter() - parse_start) * 1000.0
                    if self._telemetry:
                        info = infer_parser_info(parser_impl, [])
                        self._telemetry.record_parse(
                            path=str(path),
                            parser=info["parser"],
                            status="error",
                            duration_ms=duration_ms,
                            chunk_count=0,
                            truncated=False,
                            llm_provider=info.get("llm_provider"),
                            llm_model=info.get("llm_model"),
                            trace_id=trace_id,
                            success=False,
                            error=str(exc),
                        )
                    raise
                duration_ms = (perf_counter() - parse_start) * 1000.0
                if self._telemetry:
                    info = infer_parser_info(parser_impl, chunks)
                    status = infer_parse_status(chunks)
                    schema_mismatch, schema_missing, schema_unknown = infer_schema_issues(chunks)
                    self._telemetry.record_parse(
                        path=str(path),
                        parser=info["parser"],
                        status=status,
                        duration_ms=duration_ms,
                        chunk_count=len(chunks),
                        truncated=infer_truncated(chunks),
                        llm_schema_mismatch=schema_mismatch,
                        llm_schema_missing=schema_missing,
                        llm_schema_unknown=schema_unknown,
                        llm_provider=info.get("llm_provider"),
                        llm_model=info.get("llm_model"),
                        trace_id=trace_id,
                    )
                doc_chunk_nodes = self._doc_nodes_from_chunks(path, chunks, parser_impl, trace_id=trace_id)
                if not doc_chunk_nodes:
                    continue
                self.graph_store.upsert_nodes(doc_chunk_nodes)
                doc_nodes.extend(doc_chunk_nodes)
                stats.markdown_files += 1
                stats.doc_blocks += len(doc_chunk_nodes)
                stats.nodes += len(doc_chunk_nodes)
                if self.config.include_doc_chunks:
                    chunk_nodes = self._chunk_nodes_from_chunks(path, chunks, parser_impl, trace_id=trace_id)
                    if chunk_nodes:
                        self.graph_store.upsert_nodes(chunk_nodes)
                        stats.nodes += len(chunk_nodes)
                        stats.doc_chunks += len(chunk_nodes)
                        chunk_edges = self._doc_chunk_edges(path, chunks, parser_impl, trace_id=trace_id)
                        if chunk_edges:
                            self.graph_store.upsert_edges(chunk_edges)
                            stats.edges += len(chunk_edges)
                            stats.doc_chunk_links += len(chunk_edges)
        if self.config.link_docs and doc_nodes and symbol_nodes:
            link_cfg = DocLinkConfig(max_links_per_block=self.config.doc_link_max_per_block)
            link_edges = link_doc_blocks(doc_nodes, symbol_nodes, config=link_cfg)
            if link_edges:
                self.graph_store.upsert_edges(link_edges)
                stats.edges += len(link_edges)
                stats.doc_links += len(link_edges)
        if self.config.resolve_cross_file_calls and call_data and symbol_nodes:
            cross_edges = _resolve_cross_file_calls(call_data, symbol_nodes, self.graph_store, trace_id=trace_id)
            if cross_edges:
                self.graph_store.upsert_edges(cross_edges)
                stats.edges += len(cross_edges)
                stats.cross_file_calls += len(cross_edges)
        return stats

    def _doc_nodes_from_chunks(
        self,
        path: Path,
        chunks: List[DocumentChunk],
        parser,
        trace_id: str | None = None,
    ) -> List[Node]:
        rel_path = path.relative_to(self.repo_root).as_posix()
        nodes: List[Node] = []
        for chunk in chunks:
            heading = chunk.metadata.get("heading") or Path(path).stem
            line_start = chunk.metadata.get("line_start")
            line_end = chunk.metadata.get("line_end")
            properties = {
                "name": heading,
                "path": rel_path,
                "text": chunk.text,
            }
            for key, value in (chunk.metadata or {}).items():
                if key not in properties and value is not None:
                    properties[key] = value
            if chunk.metadata.get("heading"):
                properties["heading"] = chunk.metadata.get("heading")
            if line_start is not None:
                properties["line_start"] = line_start
            if line_end is not None:
                properties["line_end"] = line_end
            source_chunk = chunk.id
            if line_start is not None and line_end is not None:
                source_chunk = f"{line_start}-{line_end}"
            nodes.append(
                Node(
                    id=f"DocBlock:{rel_path}:{chunk.id}",
                    type="DocBlock",
                    properties=properties,
                    provenance=Provenance(
                        source_id=rel_path,
                        source_chunk=source_chunk,
                        extractor=parser.__class__.__name__,
                        confidence=1.0,
                        trace_id=trace_id,
                    ),
                )
            )
        return nodes

    def _chunk_nodes_from_chunks(
        self, path: Path, chunks: List[DocumentChunk], parser, trace_id: str | None = None
    ) -> List[Node]:
        rel_path = path.relative_to(self.repo_root).as_posix()
        nodes: List[Node] = []
        for chunk in chunks:
            metadata = dict(chunk.metadata or {})
            source_chunk = metadata.get("chunk_id") or chunk.id
            properties = {"text": chunk.text, **metadata, "path": rel_path}
            if "name" not in properties:
                properties["name"] = metadata.get("heading") or chunk.id
            nodes.append(
                Node(
                    id=f"DocChunk:{rel_path}:{chunk.id}",
                    type="DocumentChunk",
                    properties=properties,
                    provenance=Provenance(
                        source_id=rel_path,
                        source_chunk=str(source_chunk),
                        extractor=parser.__class__.__name__,
                        confidence=1.0,
                        trace_id=trace_id,
                    ),
                )
            )
        return nodes

    def _doc_chunk_edges(
        self, path: Path, chunks: List[DocumentChunk], parser, trace_id: str | None = None
    ) -> List[Edge]:
        rel_path = path.relative_to(self.repo_root).as_posix()
        edges: List[Edge] = []
        for chunk in chunks:
            doc_id = f"DocBlock:{rel_path}:{chunk.id}"
            chunk_id = f"DocChunk:{rel_path}:{chunk.id}"
            edge_id = f"CHUNK_OF:{chunk_id}->{doc_id}"
            source_chunk = chunk.metadata.get("chunk_id") or chunk.id
            edges.append(
                Edge(
                    id=edge_id,
                    src=chunk_id,
                    dst=doc_id,
                    type="CHUNK_OF",
                    properties={},
                    provenance=Provenance(
                        source_id=rel_path,
                        source_chunk=str(source_chunk),
                        extractor=parser.__class__.__name__,
                        confidence=1.0,
                        trace_id=trace_id,
                    ),
                )
            )
        return edges


def _should_skip(path: Path, config: RepoIngestConfig) -> bool:
    if not config.include_hidden and any(part.startswith(".") for part in path.parts):
        return True
    if any(part in config.exclude_dirs for part in path.parts):
        return True
    if config.max_file_bytes is not None:
        try:
            if path.stat().st_size > config.max_file_bytes:
                return True
        except OSError:
            return True
    return False


def _walk_doc_files(
    root: Path,
    extensions: Iterable[str],
    exclude_dirs: Iterable[str],
    include_hidden: bool,
) -> Iterable[Path]:
    excluded = set(exclude_dirs)
    ext_set = { (ext if ext.startswith(".") else f".{ext}").lower() for ext in extensions}
    if not ext_set:
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in ext_set:
            continue
        if not include_hidden and any(part.startswith(".") for part in path.parts):
            continue
        if any(part in excluded for part in path.parts):
            continue
        yield path


def _resolve_cross_file_calls(
    call_data: List[CallFileData],
    symbol_nodes: List[Node],
    graph_store: GraphStore,
    trace_id: str | None = None,
) -> List[Edge]:
    node_by_qual: dict[str, Node] = {}
    modules_by_name: dict[str, Node] = {}
    functions_by_name: dict[str, list[Node]] = {}
    classes_by_name: dict[str, list[Node]] = {}
    methods_by_class: dict[str, dict[str, Node]] = {}

    for node in symbol_nodes:
        qual = node.properties.get("qualname")
        name = node.properties.get("name")
        if qual:
            node_by_qual[str(qual)] = node
        if node.type == "Module" and qual:
            modules_by_name[str(qual)] = node
        if node.type == "Function" and name:
            functions_by_name.setdefault(str(name), []).append(node)
        if node.type == "Class" and name:
            classes_by_name.setdefault(str(name), []).append(node)
        if node.type == "Method" and qual and name:
            class_qual = str(qual).rsplit(".", 1)[0]
            methods_by_class.setdefault(class_qual, {})[str(name)] = node

    edges: list[Edge] = []
    existing_edge_ids = set()
    iter_edges = getattr(graph_store, "iter_edges", None)
    if callable(iter_edges):
        for edge in iter_edges():
            existing_edge_ids.add(edge.id)

    for file_data in call_data:
        for call in file_data.call_sites:
            src_node = node_by_qual.get(call.caller_qualname)
            if src_node is None:
                continue
            dst_node = _resolve_call_target_cross_file(
                call,
                file_data.imports,
                node_by_qual,
                modules_by_name,
                functions_by_name,
                classes_by_name,
                methods_by_class,
            )
            if dst_node is None:
                continue
            edge_id = f"CALLS:{src_node.id}->{dst_node.id}:{call.lineno}"
            if edge_id in existing_edge_ids:
                continue
            edges.append(
                Edge(
                    id=edge_id,
                    src=src_node.id,
                    dst=dst_node.id,
                    type="CALLS",
                    properties={"lineno": call.lineno, "resolution": "cross_file"},
                    provenance=Provenance(
                        source_id=file_data.path,
                        source_chunk=f"{call.lineno}-{call.lineno}",
                        extractor="RepoIngestor",
                        confidence=0.6,
                        trace_id=trace_id,
                    ),
                )
            )
            existing_edge_ids.add(edge_id)
    return edges


def _resolve_call_target_cross_file(
    call,
    imports: dict[str, str],
    node_by_qual: dict[str, Node],
    modules_by_name: dict[str, Node],
    functions_by_name: dict[str, list[Node]],
    classes_by_name: dict[str, list[Node]],
    methods_by_class: dict[str, dict[str, Node]],
) -> Node | None:
    base = call.base_name
    func_name = call.func_name

    if base:
        # self/cls instance calls
        if base in {"self", "cls", "this"} and call.caller_class:
            return methods_by_class.get(call.caller_class, {}).get(func_name)

        # imported symbol or module
        target = imports.get(base)
        if target:
            if target in node_by_qual:
                target_node = node_by_qual[target]
                if target_node.type == "Class":
                    return methods_by_class.get(target, {}).get(func_name)
            if target in modules_by_name:
                candidate = f"{target}.{func_name}"
                return node_by_qual.get(candidate)

        # dotted base name (module or class)
        module_name = _resolve_module_from_base(base, imports, modules_by_name)
        if module_name:
            candidate = f"{module_name}.{func_name}"
            return node_by_qual.get(candidate)

        # class name unique in repo
        if base in classes_by_name and len(classes_by_name[base]) == 1:
            class_qual = classes_by_name[base][0].properties.get("qualname")
            if class_qual:
                return methods_by_class.get(str(class_qual), {}).get(func_name)
        return None

    # direct name call
    target = imports.get(func_name)
    if target:
        if target in node_by_qual:
            target_node = node_by_qual[target]
            if target_node.type == "Module":
                return None
            return target_node
        if target in modules_by_name:
            return None
    funcs = functions_by_name.get(func_name)
    if funcs and len(funcs) == 1:
        return funcs[0]
    classes = classes_by_name.get(func_name)
    if classes and len(classes) == 1:
        return classes[0]
    return None


def _resolve_module_from_base(
    base: str,
    imports: dict[str, str],
    modules_by_name: dict[str, Node],
) -> str | None:
    if base in modules_by_name:
        return base
    if "." in base:
        first, rest = base.split(".", 1)
        target = imports.get(first)
        if target and target in modules_by_name:
            candidate = f"{target}.{rest}"
            if candidate in modules_by_name:
                return candidate
    target = imports.get(base)
    if target and target in modules_by_name:
        return target
    return None
