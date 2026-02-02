from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from tree_sitter import Language, Parser
from tree_sitter import Node as TSNode
from tree_sitter_typescript import language_tsx, language_typescript

from kglib.core.models import Edge, Node, Provenance
from kglib.ingest.code_ast import DEFAULT_EXCLUDE_DIRS, CallFileData, CallSite

DEFAULT_TYPESCRIPT_EXTENSIONS: tuple[str, ...] = (".ts", ".tsx", ".d.ts", ".mts", ".cts")


@dataclass(frozen=True)
class _TsSymbol:
    name: str
    qualname: str
    kind: str
    path: Path
    lineno: int
    end_lineno: int
    col: int
    end_col: int
    docstring: str | None
    signature: str | None
    snippet: str
    class_qual: str | None = None


@dataclass(frozen=True)
class _CallableInfo:
    qualname: str
    class_qual: str | None
    kind: str


class _SourceIndex:
    def __init__(self, source_bytes: bytes) -> None:
        self._source = source_bytes
        self._line_starts = [0]
        for idx, byte in enumerate(source_bytes):
            if byte == 10:  # "\n"
                self._line_starts.append(idx + 1)

    def line_col(self, byte_index: int) -> tuple[int, int]:
        line_no = bisect_right(self._line_starts, byte_index)
        line_start = self._line_starts[line_no - 1]
        return line_no, byte_index - line_start


class TypeScriptSymbolExtractor:
    """AST extractor for TypeScript/TSX files using tree-sitter."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = Path(repo_root)
        ts_lang = Language(language_typescript())
        tsx_lang = Language(language_tsx())
        self._ts_parser = Parser()
        self._ts_parser.language = ts_lang
        self._tsx_parser = Parser()
        self._tsx_parser.language = tsx_lang

    def extract_file(
        self,
        path: Path,
        collect_call_data: bool = False,
        extensions: Iterable[str] | None = None,
    ) -> tuple[List[Node], List[Edge], CallFileData | None]:
        source = path.read_text(encoding="utf-8", errors="ignore")
        source_bytes = source.encode("utf-8", errors="ignore")
        parser = self._parser_for_path(path)
        tree = parser.parse(source_bytes)
        root = tree.root_node
        index = _SourceIndex(source_bytes)

        rel_path = path.relative_to(self.repo_root)
        module_name = _module_name_from_path(rel_path)

        module_symbol = _TsSymbol(
            name=module_name,
            qualname=module_name,
            kind="Module",
            path=rel_path,
            lineno=1,
            end_lineno=max(1, source.count("\n") + 1),
            col=0,
            end_col=0,
            docstring=_file_header_doc(source_bytes),
            signature="",
            snippet=source[: min(len(source), 200)],
        )

        symbols: list[_TsSymbol] = [module_symbol]
        callable_nodes: dict[int, _CallableInfo] = {}
        class_bases: dict[str, list[str]] = {}

        def visit(node: TSNode, scope: list[str], current_class: str | None) -> None:
            node_type = node.type

            if node_type == "export_statement":
                if node.named_children:
                    exported = node.named_children[0]
                    if exported.type == "class":
                        name = _node_name(exported, source_bytes) or "default"
                        qual = _qualname(module_name, scope, name)
                        symbols.append(
                            _build_symbol("Class", name, qual, exported, rel_path, source_bytes, index)
                        )
                        class_bases[qual] = _class_base_names(exported, source_bytes)
                        scope.append(name)
                        for child in exported.named_children:
                            visit(child, scope, qual)
                        scope.pop()
                        return
                    if exported.type in {"function_expression", "arrow_function"}:
                        name = _node_name(exported, source_bytes) or "default"
                        qual = _qualname(module_name, scope, name)
                        symbols.append(
                            _build_symbol("Function", name, qual, exported, rel_path, source_bytes, index)
                        )
                        callable_nodes[id(exported)] = _CallableInfo(qual, current_class, "Function")
                        scope.append(name)
                        for child in exported.named_children:
                            visit(child, scope, current_class)
                        scope.pop()
                        return

            if node_type == "class_declaration":
                name = _node_name(node, source_bytes) or _anon_name("Class", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("Class", name, qual, node, rel_path, source_bytes, index))
                class_bases[qual] = _class_base_names(node, source_bytes)
                scope.append(name)
                for child in node.named_children:
                    visit(child, scope, qual)
                scope.pop()
                return

            if node_type == "interface_declaration":
                name = _node_name(node, source_bytes) or _anon_name("Interface", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("Interface", name, qual, node, rel_path, source_bytes, index))
                scope.append(name)
                for child in node.named_children:
                    visit(child, scope, qual)
                scope.pop()
                return

            if node_type in {"module_declaration", "namespace_declaration", "internal_module"}:
                name = _node_name(node, source_bytes) or _anon_name("Namespace", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("Namespace", name, qual, node, rel_path, source_bytes, index))
                scope.append(name)
                for child in node.named_children:
                    visit(child, scope, current_class)
                scope.pop()
                return

            if node_type == "enum_declaration":
                name = _node_name(node, source_bytes) or _anon_name("Enum", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("Enum", name, qual, node, rel_path, source_bytes, index))

            if node_type == "type_alias_declaration":
                name = _node_name(node, source_bytes) or _anon_name("TypeAlias", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("TypeAlias", name, qual, node, rel_path, source_bytes, index))

            if node_type == "function_declaration":
                name = _node_name(node, source_bytes) or _anon_name("Function", index, node)
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol("Function", name, qual, node, rel_path, source_bytes, index))
                callable_nodes[id(node)] = _CallableInfo(qual, current_class, "Function")
                scope.append(name)
                for child in node.named_children:
                    visit(child, scope, current_class)
                scope.pop()
                return

            if node_type in {"method_definition", "method_signature", "abstract_method_signature"}:
                name = _node_name(node, source_bytes) or _anon_name("Method", index, node)
                kind = "Method" if current_class else "Function"
                qual = _qualname(module_name, scope, name)
                symbols.append(_build_symbol(kind, name, qual, node, rel_path, source_bytes, index))
                callable_nodes[id(node)] = _CallableInfo(qual, current_class, kind)
                scope.append(name)
                for child in node.named_children:
                    visit(child, scope, current_class)
                scope.pop()
                return

            if node_type == "variable_declarator":
                name = _variable_name(node, source_bytes)
                init = node.child_by_field_name("value") or node.child_by_field_name("initializer")
                if name and init is not None:
                    if init.type == "class":
                        qual = _qualname(module_name, scope, name)
                        symbols.append(
                            _build_symbol("Class", name, qual, init, rel_path, source_bytes, index)
                        )
                        class_bases[qual] = _class_base_names(init, source_bytes)
                        scope.append(name)
                        for child in init.named_children:
                            visit(child, scope, qual)
                        scope.pop()
                        return
                    if init.type in {"arrow_function", "function"}:
                        kind = "Method" if current_class else "Function"
                        qual = _qualname(module_name, scope, name)
                        symbols.append(_build_symbol(kind, name, qual, init, rel_path, source_bytes, index))
                        callable_nodes[id(init)] = _CallableInfo(qual, current_class, kind)
                    else:
                        qual = _qualname(module_name, scope, name)
                        symbols.append(_build_symbol("Variable", name, qual, node, rel_path, source_bytes, index))

            for child in node.named_children:
                visit(child, scope, current_class)

        visit(root, [], None)

        node_objects = [_symbol_to_node(sym, self.repo_root) for sym in symbols]
        node_by_qual = {node.properties.get("qualname"): node for node in node_objects}
        functions_by_name = _functions_by_name(node_objects)
        classes_by_name = _classes_by_name(node_objects)
        methods_by_class = _methods_by_class(node_objects)

        edges: list[Edge] = []
        module_node = node_objects[0]
        for node in node_objects[1:]:
            edges.append(
                Edge(
                    id=f"DEFINES:{module_symbol.qualname}->{node.properties.get('qualname')}",
                    src=module_node.id,
                    dst=node.id,
                    type="DEFINES",
                    properties={},
                    provenance=node.provenance,
                )
            )

        import_edges, imports = _collect_imports(
            root,
            module_symbol.qualname,
            rel_path,
            source_bytes,
            index,
            self.repo_root,
            extensions=extensions,
        )
        edges.extend(import_edges)

        call_edges, call_sites = _collect_calls(
            root,
            module_symbol.qualname,
            source_bytes,
            index,
            callable_nodes,
            functions_by_name,
            classes_by_name,
            methods_by_class,
            class_bases,
            node_by_qual,
        )
        edges.extend(call_edges)

        call_data = None
        if collect_call_data:
            call_data = CallFileData(
                path=rel_path.as_posix(),
                module=module_symbol.qualname,
                imports=imports,
                call_sites=call_sites,
            )

        return node_objects, edges, call_data

    def _parser_for_path(self, path: Path) -> Parser:
        if path.suffix.lower() == ".tsx":
            return self._tsx_parser
        return self._ts_parser


def walk_typescript_files(
    root: Path,
    exclude_dirs: Iterable[str] | None = None,
    include_hidden: bool = False,
    extensions: Iterable[str] | None = None,
) -> Iterable[Path]:
    excluded = set(exclude_dirs or DEFAULT_EXCLUDE_DIRS)
    ext_list = tuple(ext.lower() for ext in (extensions or DEFAULT_TYPESCRIPT_EXTENSIONS))
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not include_hidden and any(part.startswith(".") for part in path.parts):
            continue
        if any(part in excluded for part in path.parts):
            continue
        if _is_ts_path(path, ext_list):
            yield path


def _is_ts_path(path: Path, extensions: Iterable[str]) -> bool:
    name = path.name.lower()
    ext_set = {ext.lower() for ext in extensions}
    if name.endswith(".d.ts"):
        return ".d.ts" in ext_set
    for ext in ext_set:
        if ext != ".d.ts" and name.endswith(ext):
            return True
    return False


def _module_name_from_path(rel_path: Path) -> str:
    stripped = _strip_ts_suffix(rel_path)
    return ".".join(stripped.parts)


def _strip_ts_suffix(path: Path) -> Path:
    name = path.name
    lowered = name.lower()
    for ext in (".d.ts", ".tsx", ".ts", ".mts", ".cts"):
        if lowered.endswith(ext):
            return path.with_name(name[: -len(ext)])
    return path.with_suffix("")


def _qualname(module: str, scope: list[str], name: str) -> str:
    if scope:
        return f"{module}.{'.'.join(scope)}.{name}"
    return f"{module}.{name}"


def _node_text(node: TSNode, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def _node_name(node: TSNode, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _clean_identifier(_node_text(name_node, source_bytes))
    for child in node.named_children:
        if child.type in {
            "identifier",
            "property_identifier",
            "type_identifier",
            "string",
        }:
            return _clean_identifier(_node_text(child, source_bytes))
    return None


def _variable_name(node: TSNode, source_bytes: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return None
    if name_node.type in {"identifier", "property_identifier", "type_identifier"}:
        return _clean_identifier(_node_text(name_node, source_bytes))
    return None


def _clean_identifier(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith(("'", '"')) and cleaned.endswith(("'", '"')) and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    return cleaned


def _anon_name(prefix: str, index: _SourceIndex, node: TSNode) -> str:
    line, _col = index.line_col(node.start_byte)
    return f"{prefix}@{line}"


def _leading_jsdoc(source_bytes: bytes, start_byte: int) -> str:
    prefix = source_bytes[:start_byte].decode("utf-8", errors="ignore")
    idx = prefix.rfind("/**")
    if idx == -1:
        return ""
    end = prefix.find("*/", idx)
    if end == -1:
        return ""
    if prefix[end + 2 :].strip():
        return ""
    raw = prefix[idx : end + 2]
    lines = raw.splitlines()
    cleaned: list[str] = []
    for line in lines:
        line = line.strip()
        if line.startswith("/**"):
            line = line[3:]
        if line.endswith("*/"):
            line = line[:-2]
        if line.startswith("*"):
            line = line[1:]
        cleaned.append(line.strip())
    return "\n".join([line for line in cleaned if line]).strip()


def _file_header_doc(source_bytes: bytes) -> str:
    text = source_bytes.decode("utf-8", errors="ignore")
    stripped = text.lstrip()
    if not stripped.startswith("/**"):
        return ""
    end = stripped.find("*/")
    if end == -1:
        return ""
    raw = stripped[: end + 2]
    lines = raw.splitlines()
    cleaned: list[str] = []
    for line in lines:
        line = line.strip()
        if line.startswith("/**"):
            line = line[3:]
        if line.endswith("*/"):
            line = line[:-2]
        if line.startswith("*"):
            line = line[1:]
        cleaned.append(line.strip())
    return "\n".join([line for line in cleaned if line]).strip()


def _signature_from_node(node: TSNode, source_bytes: bytes, max_len: int = 200) -> str:
    text = _node_text(node, source_bytes)
    for token in ("{", "=>", ";"):
        idx = text.find(token)
        if idx != -1:
            text = text[:idx]
            break
    text = " ".join(text.split())
    if len(text) > max_len:
        return text[:max_len]
    return text


def _build_symbol(
    kind: str,
    name: str,
    qual: str,
    node: TSNode,
    rel_path: Path,
    source_bytes: bytes,
    index: _SourceIndex,
) -> _TsSymbol:
    start_line, start_col = index.line_col(node.start_byte)
    end_line, end_col = index.line_col(node.end_byte)
    snippet = _node_text(node, source_bytes)
    if len(snippet) > 400:
        snippet = snippet[:400]
    return _TsSymbol(
        name=name,
        qualname=qual,
        kind=kind,
        path=rel_path,
        lineno=start_line,
        end_lineno=end_line,
        col=start_col,
        end_col=end_col,
        docstring=_leading_jsdoc(source_bytes, node.start_byte),
        signature=_signature_from_node(node, source_bytes) if kind in {"Function", "Method"} else "",
        snippet=snippet,
    )


def _symbol_to_node(sym: _TsSymbol, repo_root: Path) -> Node:
    rel_path = sym.path.as_posix()
    return Node(
        id=f"{sym.kind}:{rel_path}:{sym.qualname}",
        type=sym.kind,
        properties={
            "name": sym.name,
            "qualname": sym.qualname,
            "path": rel_path,
            "doc": sym.docstring or "",
            "signature": sym.signature or "",
            "snippet": sym.snippet,
            "lineno": sym.lineno,
            "end_lineno": sym.end_lineno,
            "col": sym.col,
            "end_col": sym.end_col,
            "language": "typescript",
        },
        provenance=Provenance(
            source_id=rel_path,
            source_chunk=f"{sym.lineno}-{sym.end_lineno}:{sym.col}-{sym.end_col}",
            extractor="TypeScriptSymbolExtractor",
            confidence=1.0,
        ),
    )


def _class_base_names(node: TSNode, source_bytes: bytes) -> list[str]:
    base_node = node.child_by_field_name("superclass")
    if base_node is None:
        return []
    name = _identifier_from_expr(base_node, source_bytes)
    return [name] if name else []


def _identifier_from_expr(node: TSNode | None, source_bytes: bytes) -> str | None:
    if node is None:
        return None
    if node.type in {"identifier", "property_identifier", "type_identifier", "this", "super"}:
        return _clean_identifier(_node_text(node, source_bytes))
    if node.type in {"member_expression", "optional_member_expression", "property_access_expression"}:
        obj = node.child_by_field_name("object") or node.child_by_field_name("expression")
        prop = node.child_by_field_name("property") or node.child_by_field_name("name")
        base = _identifier_from_expr(obj, source_bytes)
        name = _identifier_from_expr(prop, source_bytes)
        if base and name:
            return f"{base}.{name}"
    if node.type == "parenthesized_expression":
        inner = node.named_children[0] if node.named_children else None
        return _identifier_from_expr(inner, source_bytes)
    return None


def _collect_imports(
    root: TSNode,
    module_name: str,
    rel_path: Path,
    source_bytes: bytes,
    index: _SourceIndex,
    repo_root: Path,
    extensions: Iterable[str] | None = None,
) -> tuple[list[Edge], dict[str, str]]:
    edges: list[Edge] = []
    imports: dict[str, str] = {}
    for node in root.named_children:
        if node.type not in {"import_statement", "export_statement"}:
            continue
        source_node = node.child_by_field_name("source")
        if source_node is None:
            for child in node.named_children:
                if child.type == "string":
                    source_node = child
                    break
        module_spec = _clean_identifier(_node_text(source_node, source_bytes)) if source_node else ""
        resolved_module = _resolve_module_specifier(rel_path, module_spec, repo_root, extensions=extensions)
        target_module = resolved_module or module_spec

        def add_edge(dst: str, lineno: int) -> None:
            edges.append(
                Edge(
                    id=f"IMPORTS:{module_name}->{dst}",
                    src=f"Module:{rel_path.as_posix()}:{module_name}",
                    dst=dst,
                    type="IMPORTS",
                    properties={},
                    provenance=Provenance(
                        source_id=rel_path.as_posix(),
                        source_chunk=f"{lineno}-{lineno}",
                        extractor="TypeScriptSymbolExtractor",
                        confidence=1.0,
                    ),
                )
            )

        lineno, _col = index.line_col(node.start_byte)

        clause = node.child_by_field_name("import_clause")
        export_clause = None
        if node.type == "export_statement":
            for child in node.named_children:
                if child.type == "export_clause":
                    export_clause = child
                    break
        if clause is None and export_clause is None:
            # Bare import/export "module";
            if target_module:
                add_edge(target_module, lineno)
            continue

        if clause is not None:
            # Default import (identifier directly under clause)
            default_name = None
            for child in clause.named_children:
                if child.type in {"identifier", "property_identifier"}:
                    default_name = _clean_identifier(_node_text(child, source_bytes))
                    break
            if default_name:
                imports[default_name] = target_module
                if target_module:
                    add_edge(target_module, lineno)

            # Namespace import: import * as ns from "module"
            for child in clause.named_children:
                if child.type == "namespace_import":
                    name_node = child.child_by_field_name("name")
                    ns_name = _clean_identifier(_node_text(name_node, source_bytes)) if name_node else None
                    if ns_name:
                        imports[ns_name] = target_module
                        if target_module:
                            add_edge(target_module, lineno)

            # Named imports
            named = None
            for child in clause.named_children:
                if child.type == "named_imports":
                    named = child
                    break
            if named:
                for spec in named.named_children:
                    if spec.type != "import_specifier":
                        continue
                    imported_node = spec.child_by_field_name("name")
                    local_node = spec.child_by_field_name("alias")
                    imported_name = (
                        _clean_identifier(_node_text(imported_node, source_bytes))
                        if imported_node
                        else None
                    )
                    local_name = (
                        _clean_identifier(_node_text(local_node, source_bytes)) if local_node else None
                    )
                    if imported_name:
                        local = local_name or imported_name
                        target = f"{target_module}.{imported_name}" if target_module else imported_name
                        imports[local] = target
                        if target_module:
                            add_edge(target, lineno)

        if export_clause is not None:
            for spec in export_clause.named_children:
                if spec.type != "export_specifier":
                    continue
                exported_node = spec.child_by_field_name("name")
                exported_name = (
                    _clean_identifier(_node_text(exported_node, source_bytes)) if exported_node else None
                )
                if exported_name and target_module:
                    add_edge(f"{target_module}.{exported_name}", lineno)

    return edges, imports


def _collect_calls(
    root: TSNode,
    module_name: str,
    source_bytes: bytes,
    index: _SourceIndex,
    callable_nodes: dict[int, _CallableInfo],
    functions_by_name: dict[str, list[Node]],
    classes_by_name: dict[str, list[Node]],
    methods_by_class: dict[str, dict[str, Node]],
    class_bases: dict[str, list[str]],
    node_by_qual: dict[str, Node],
) -> tuple[list[Edge], list[CallSite]]:
    edges: list[Edge] = []
    call_sites: list[CallSite] = []
    seen_edges: set[str] = set()

    def visit(node: TSNode, caller: _CallableInfo | None) -> None:
        info = callable_nodes.get(id(node))
        if info is not None:
            caller = info

        if node.type in {"call_expression", "new_expression", "optional_call_expression"}:
            function_node = node.child_by_field_name("function") or node.child_by_field_name("constructor")
            if function_node is None and node.named_children:
                function_node = node.named_children[0]
            base, func = _call_target(function_node, source_bytes)
            if caller and func:
                lineno, _col = index.line_col(node.start_byte)
                call_sites.append(
                    CallSite(
                        caller_qualname=caller.qualname,
                        caller_class=caller.class_qual,
                        func_name=func,
                        base_name=base,
                        lineno=lineno,
                    )
                )
                target = _resolve_call_target_in_file(
                    base,
                    func,
                    caller.class_qual,
                    functions_by_name,
                    classes_by_name,
                    methods_by_class,
                    class_bases,
                    node_by_qual,
                    is_new=node.type == "new_expression",
                )
                if target is not None:
                    src_node = node_by_qual.get(caller.qualname)
                    if src_node is not None:
                        edge_id = f"CALLS:{src_node.id}->{target.id}:{lineno}"
                        if edge_id not in seen_edges:
                            seen_edges.add(edge_id)
                            edges.append(
                                Edge(
                                    id=edge_id,
                                    src=src_node.id,
                                    dst=target.id,
                                    type="CALLS",
                                    properties={"lineno": lineno},
                                    provenance=Provenance(
                                        source_id=src_node.properties.get("path", ""),
                                        source_chunk=f"{lineno}-{lineno}",
                                        extractor="TypeScriptSymbolExtractor",
                                        confidence=0.9,
                                    ),
                                )
                            )

        for child in node.named_children:
            visit(child, caller)

    visit(root, None)
    return edges, call_sites


def _call_target(node: TSNode | None, source_bytes: bytes) -> tuple[str | None, str | None]:
    if node is None:
        return None, None
    if node.type in {"identifier", "property_identifier", "type_identifier"}:
        return None, _clean_identifier(_node_text(node, source_bytes))
    if node.type in {"member_expression", "optional_member_expression", "property_access_expression"}:
        obj = node.child_by_field_name("object") or node.child_by_field_name("expression")
        prop = node.child_by_field_name("property") or node.child_by_field_name("name")
        base = _identifier_from_expr(obj, source_bytes)
        func = _identifier_from_expr(prop, source_bytes)
        return base, func
    if node.type == "optional_chain" and node.named_children:
        return _call_target(node.named_children[0], source_bytes)
    return None, None


def _resolve_call_target_in_file(
    base: str | None,
    func: str,
    caller_class: str | None,
    functions_by_name: dict[str, list[Node]],
    classes_by_name: dict[str, list[Node]],
    methods_by_class: dict[str, dict[str, Node]],
    class_bases: dict[str, list[str]],
    node_by_qual: dict[str, Node],
    is_new: bool = False,
) -> Node | None:
    if base:
        if base in {"this", "self", "cls"} and caller_class:
            return methods_by_class.get(caller_class, {}).get(func)
        if base == "super" and caller_class:
            for base_name in class_bases.get(caller_class, []):
                candidates = classes_by_name.get(base_name, [])
                if len(candidates) == 1:
                    class_qual = candidates[0].properties.get("qualname")
                    if class_qual:
                        target = methods_by_class.get(str(class_qual), {}).get(func)
                        if target is not None:
                            return target
            return None
        candidates = classes_by_name.get(base, [])
        if len(candidates) == 1:
            class_qual = candidates[0].properties.get("qualname")
            if class_qual:
                return methods_by_class.get(str(class_qual), {}).get(func)
        if base in node_by_qual:
            candidate = f"{base}.{func}"
            return node_by_qual.get(candidate)
        if "." in base:
            candidate = f"{base}.{func}"
            return node_by_qual.get(candidate)
        return None

    if is_new:
        candidates = classes_by_name.get(func, [])
        if len(candidates) == 1:
            return candidates[0]

    funcs = functions_by_name.get(func)
    if funcs and len(funcs) == 1:
        return funcs[0]
    return None


def _functions_by_name(nodes: Iterable[Node]) -> dict[str, list[Node]]:
    funcs: dict[str, list[Node]] = {}
    for node in nodes:
        if node.type != "Function":
            continue
        name = node.properties.get("name")
        if not name:
            continue
        funcs.setdefault(str(name), []).append(node)
    return funcs


def _classes_by_name(nodes: Iterable[Node]) -> dict[str, list[Node]]:
    classes: dict[str, list[Node]] = {}
    for node in nodes:
        if node.type != "Class":
            continue
        name = node.properties.get("name")
        if not name:
            continue
        classes.setdefault(str(name), []).append(node)
    return classes


def _methods_by_class(nodes: Iterable[Node]) -> dict[str, dict[str, Node]]:
    methods: dict[str, dict[str, Node]] = {}
    for node in nodes:
        if node.type != "Method":
            continue
        qual = node.properties.get("qualname")
        name = node.properties.get("name")
        if not qual or not name:
            continue
        class_qual = str(qual).rsplit(".", 1)[0]
        methods.setdefault(class_qual, {})[str(name)] = node
    return methods


def _resolve_module_specifier(
    rel_path: Path,
    spec: str,
    repo_root: Path,
    extensions: Iterable[str] | None = None,
) -> str | None:
    if not spec or not spec.startswith("."):
        return None
    base = (repo_root / rel_path).parent / spec
    ext_list = tuple((extensions or DEFAULT_TYPESCRIPT_EXTENSIONS))
    candidates = []
    if base.suffix:
        candidates.append(base)
    else:
        for ext in ext_list:
            if ext == ".d.ts":
                candidates.append(Path(f"{base.as_posix()}{ext}"))
            else:
                candidates.append(base.with_suffix(ext))
        for ext in ext_list:
            if ext == ".d.ts":
                candidates.append(base / f"index{ext}")
            else:
                candidates.append(base / f"index{ext}")
    for candidate in candidates:
        try:
            rel = candidate.relative_to(repo_root)
        except ValueError:
            continue
        if candidate.exists():
            return _module_name_from_path(rel)
    return None
