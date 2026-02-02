from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import asttokens
import libcst as cst
from griffe import load as griffe_load

from kglib.core.models import Edge, Node, Provenance
from kglib.ingest.tests_examples import detect_tests_examples


DEFAULT_EXCLUDE_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}


@dataclass
class Symbol:
    name: str
    qualname: str
    kind: str  # Module, Class, Function, Method
    path: Path
    lineno: int
    end_lineno: int
    col_offset: int
    end_col_offset: int
    docstring: str | None
    signature: str | None
    snippet: str


@dataclass(frozen=True)
class CallSite:
    caller_qualname: str
    caller_class: str | None
    func_name: str
    base_name: str | None
    lineno: int


@dataclass(frozen=True)
class CallFileData:
    path: str
    module: str
    imports: dict[str, str]
    call_sites: list[CallSite]


class SymbolExtractor:
    """Production-grade AST/CST extractor for Python files.

    - Uses stdlib ast + asttokens for accurate spans/snippets.
    - Uses libcst for lossless parsing validation (future codemods).
    - Uses griffe for signature/docstring normalization.
    """

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def extract_file(self, path: Path) -> Tuple[List[Node], List[Edge]]:
        source = path.read_text(encoding="utf-8", errors="ignore")
        # Validate CST (lossless parse) — raises on hard errors.
        _ = cst.parse_module(source)

        atok = asttokens.ASTTokens(source, parse=True, filename=str(path))
        tree = atok.tree
        parent_map = _build_parent_map(tree)

        module_name = self._module_name(path)
        module_symbol = Symbol(
            name=module_name,
            qualname=module_name,
            kind="Module",
            path=path,
            lineno=1,
            end_lineno=len(source.splitlines()) or 1,
            col_offset=0,
            end_col_offset=0,
            docstring=ast.get_docstring(tree),
            signature=None,
            snippet=source[: min(len(source), 200)],
        )

        symbols: List[Symbol] = [module_symbol]
        edges: List[Edge] = []

        griffe_mod = None
        try:
            griffe_mod = griffe_load(module_name, search_paths=[str(self.repo_root)])
        except Exception:
            griffe_mod = None

        call_edges: List[Tuple[str, str | None, ast.AST, str, int]] = []
        import_edges: List[Edge] = []
        test_edges: List[Edge] = []
        class_bases: dict[str, list[str]] = {}
        # Collect function/class defs
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                class_chain = _class_chain(node, parent_map)
                sym = self._build_symbol_from_func(node, path, atok, module_name, griffe_mod, class_chain)
                symbols.append(sym)
                edges.append(self._defines_edge(module_symbol, sym))
            elif isinstance(node, ast.ClassDef):
                class_chain = _class_chain(node, parent_map, include_self=True)
                class_qual = _class_qualname(module_name, class_chain)
                class_bases[class_qual] = _base_names(node)
                sym = self._build_symbol_from_class(node, path, atok, module_name, griffe_mod, class_chain)
                symbols.append(sym)
                edges.append(self._defines_edge(module_symbol, sym))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    import_edges.append(
                        Edge(
                            id=f"IMPORTS:{module_symbol.qualname}->{alias.name}",
                            src=self._symbol_id(module_symbol),
                            dst=alias.name,
                            type="IMPORTS",
                            properties={},
                            provenance=self._prov(path, node.lineno, getattr(node, "end_lineno", node.lineno), 0, 0),
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                modname = node.module or ""
                for alias in node.names:
                    target = f"{modname}.{alias.name}" if modname else alias.name
                    import_edges.append(
                        Edge(
                            id=f"IMPORTS:{module_symbol.qualname}->{target}",
                            src=self._symbol_id(module_symbol),
                            dst=target,
                            type="IMPORTS",
                            properties={},
                            provenance=self._prov(path, node.lineno, getattr(node, "end_lineno", node.lineno), 0, 0),
                        )
                    )

        # Best-effort CALLS within file
        symbol_names = {s.name for s in symbols if s.kind in {"Function", "Method"}}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                caller_qual = _qualname_for_function(node, module_name, parent_map)
                caller_class = _qualname_for_class(node, module_name, parent_map)
                for call in [n for n in ast.walk(node) if isinstance(n, ast.Call)]:
                    callee_name: str | None = None
                    func = call.func
                    if isinstance(func, ast.Name):
                        callee_name = func.id
                    elif isinstance(func, ast.Attribute):
                        callee_name = func.attr
                    if callee_name and callee_name in symbol_names:
                        call_edges.append((caller_qual, caller_class, func, callee_name, call.lineno))

        node_objects: List[Node] = [self._symbol_to_node(s) for s in symbols]
        node_by_qual = {n.properties.get("qualname"): n for n in node_objects}
        methods_by_class = _methods_by_class(node_objects)
        functions_by_name = _functions_by_name(node_objects)
        classes_by_name = _classes_by_name(node_objects)

        for caller_qual, caller_class, func, callee_name, lineno in call_edges:
            src_node = node_by_qual.get(caller_qual)
            dst_node = _resolve_call_target(
                func,
                callee_name,
                caller_class,
                functions_by_name,
                methods_by_class,
                classes_by_name,
                class_bases,
            )
            if src_node and dst_node:
                edges.append(
                    Edge(
                        id=f"CALLS:{src_node.id}->{dst_node.id}:{lineno}",
                        src=src_node.id,
                        dst=dst_node.id,
                        type="CALLS",
                        properties={"lineno": lineno},
                        provenance=self._prov(path, lineno, lineno, 0, 0),
                    )
                )

        # Detect tests/examples and map to symbols
        test_edges.extend(detect_tests_examples(path, node_objects, self.repo_root))

        edges.extend(import_edges)
        edges.extend(test_edges)
        return node_objects, edges

    def _build_symbol_from_func(
        self,
        node: ast.AST,
        path: Path,
        atok: asttokens.ASTTokens,
        module: str,
        griffe_mod,
        class_chain: List[str] | None = None,
    ) -> Symbol:
        lineno, end_lineno, col, end_col = self._span(atok, node)
        class_chain = class_chain or []
        if class_chain:
            qual = f"{module}.{'.'.join(class_chain)}.{getattr(node, 'name', 'unknown')}"
            kind = "Method"
        else:
            qual = f"{module}.{getattr(node, 'name', 'unknown')}"
            kind = "Function"
        doc = ast.get_docstring(node)
        signature = self._griffe_signature(griffe_mod, node.name) if griffe_mod else None
        snippet = self._snippet(atok, node)
        return Symbol(
            name=node.name,
            qualname=qual,
            kind=kind,
            path=path,
            lineno=lineno,
            end_lineno=end_lineno,
            col_offset=col,
            end_col_offset=end_col,
            docstring=doc,
            signature=signature,
            snippet=snippet,
        )

    def _build_symbol_from_class(
        self,
        node: ast.ClassDef,
        path: Path,
        atok: asttokens.ASTTokens,
        module: str,
        griffe_mod,
        class_chain: List[str] | None = None,
    ) -> Symbol:
        lineno, end_lineno, col, end_col = self._span(atok, node)
        class_chain = class_chain or [node.name]
        qual = f"{module}.{'.'.join(class_chain)}"
        doc = ast.get_docstring(node)
        signature = None
        if griffe_mod and node.name in griffe_mod.members:
            try:
                signature = str(griffe_mod.members[node.name].signature)
            except Exception:
                signature = None
        snippet = self._snippet(atok, node)
        return Symbol(
            name=node.name,
            qualname=qual,
            kind="Class",
            path=path,
            lineno=lineno,
            end_lineno=end_lineno,
            col_offset=col,
            end_col_offset=end_col,
            docstring=doc,
            signature=signature,
            snippet=snippet,
        )

    def _snippet(self, atok: asttokens.ASTTokens, node: ast.AST, max_len: int = 400) -> str:
        try:
            text = atok.get_text(node)
            return text[:max_len]
        except Exception:
            return ""

    def _span(self, atok: asttokens.ASTTokens, node: ast.AST) -> Tuple[int, int, int, int]:
        try:
            start, end = atok.get_text_range(node)
            ln = atok._line_numbers  # pylint: disable=protected-access
            start_line, start_col = ln.offset_to_line(start)
            end_line, end_col = ln.offset_to_line(end)
            return start_line, end_line, start_col, end_col
        except Exception:
            return getattr(node, "lineno", 1), getattr(node, "end_lineno", getattr(node, "lineno", 1)), 0, 0

    def _griffe_signature(self, griffe_mod, name: str) -> str | None:
        try:
            obj = griffe_mod.members.get(name)
            if obj and hasattr(obj, "signature"):
                return str(obj.signature)
        except Exception:
            return None
        return None

    def _defines_edge(self, module: Symbol, sym: Symbol) -> Edge:
        return Edge(
            id=f"DEFINES:{module.qualname}->{sym.qualname}",
            src=self._symbol_id(module),
            dst=self._symbol_id(sym),
            type="DEFINES",
            properties={},
            provenance=self._prov(sym.path, sym.lineno, sym.end_lineno, sym.col_offset, sym.end_col_offset),
        )

    def _symbol_to_node(self, sym: Symbol) -> Node:
        return Node(
            id=self._symbol_id(sym),
            type=sym.kind,
            properties={
                "name": sym.name,
                "qualname": sym.qualname,
                "path": str(sym.path.relative_to(self.repo_root)),
                "doc": sym.docstring or "",
                "signature": sym.signature or "",
                "snippet": sym.snippet,
                "lineno": sym.lineno,
                "end_lineno": sym.end_lineno,
                "col": sym.col_offset,
                "end_col": sym.end_col_offset,
            },
            provenance=self._prov(sym.path, sym.lineno, sym.end_lineno, sym.col_offset, sym.end_col_offset),
        )

    def _symbol_id(self, sym: Symbol) -> str:
        rel = sym.path.relative_to(self.repo_root)
        return f"{sym.kind}:{rel}:{sym.qualname}"

    def _module_name(self, path: Path) -> str:
        rel = path.relative_to(self.repo_root)
        return ".".join(rel.with_suffix("").parts)

    def _is_method(self, node: ast.AST) -> bool:
        return bool(getattr(node, "args", None) and getattr(node.args, "args", []) and node.args.args[0].arg == "self")

    def _prov(self, path: Path, start: int, end: int, col: int, end_col: int) -> Provenance:
        return Provenance(
            source_id=str(path.relative_to(self.repo_root)),
            source_chunk=f"{start}-{end}:{col}-{end_col}",
            extractor="SymbolExtractor",
            confidence=1.0,
        )


def walk_python_files(
    root: Path,
    exclude_dirs: Iterable[str] | None = None,
    include_hidden: bool = False,
) -> Iterable[Path]:
    excluded = set(exclude_dirs or DEFAULT_EXCLUDE_DIRS)
    for p in sorted(root.rglob("*.py")):
        if not include_hidden and any(part.startswith(".") for part in p.parts):
            continue
        if any(part in excluded for part in p.parts):
            continue
        yield p


def _build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parent_map: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent_map[child] = node
    return parent_map


def _class_chain(node: ast.AST, parent_map: dict[ast.AST, ast.AST], include_self: bool = False) -> List[str]:
    names: List[str] = []
    current: ast.AST | None = node if include_self else parent_map.get(node)
    while current is not None:
        if isinstance(current, ast.ClassDef):
            names.append(current.name)
        current = parent_map.get(current)
    names.reverse()
    return names


def _class_qualname(module: str, chain: List[str]) -> str:
    return f"{module}.{'.'.join(chain)}" if chain else module


def _qualname_for_function(node: ast.AST, module: str, parent_map: dict[ast.AST, ast.AST]) -> str:
    chain = _class_chain(node, parent_map)
    if chain:
        return f"{module}.{'.'.join(chain)}.{getattr(node, 'name', 'unknown')}"
    return f"{module}.{getattr(node, 'name', 'unknown')}"


def _qualname_for_class(node: ast.AST, module: str, parent_map: dict[ast.AST, ast.AST]) -> str | None:
    chain = _class_chain(node, parent_map)
    if not chain:
        return None
    return f"{module}.{'.'.join(chain)}"


def _methods_by_class(nodes: Iterable[Node]) -> dict[str, dict[str, Node]]:
    methods: dict[str, dict[str, Node]] = {}
    for node in nodes:
        if node.type != "Method":
            continue
        qual = node.properties.get("qualname")
        name = node.properties.get("name")
        if not qual or not name:
            continue
        class_qual = qual.rsplit(".", 1)[0]
        methods.setdefault(class_qual, {})[name] = node
    return methods


def _functions_by_name(nodes: Iterable[Node]) -> dict[str, Node]:
    funcs: dict[str, Node] = {}
    for node in nodes:
        if node.type != "Function":
            continue
        name = node.properties.get("name")
        if not name:
            continue
        funcs[name] = node
    return funcs


def _classes_by_name(nodes: Iterable[Node]) -> dict[str, str]:
    classes: dict[str, str] = {}
    for node in nodes:
        if node.type != "Class":
            continue
        name = node.properties.get("name")
        qual = node.properties.get("qualname")
        if not name or not qual:
            continue
        if name in classes:
            classes[name] = ""
        else:
            classes[name] = qual
    return {name: qual for name, qual in classes.items() if qual}


def _base_names(node: ast.ClassDef) -> list[str]:
    bases: list[str] = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            bases.append(base.id)
        elif isinstance(base, ast.Attribute):
            bases.append(base.attr)
    return bases


def _resolve_call_target(
    func: ast.AST,
    callee_name: str,
    caller_class: str | None,
    functions_by_name: dict[str, Node],
    methods_by_class: dict[str, dict[str, Node]],
    classes_by_name: dict[str, str],
    class_bases: dict[str, list[str]],
) -> Node | None:
    if isinstance(func, ast.Name):
        return functions_by_name.get(callee_name)
    if isinstance(func, ast.Attribute):
        value = func.value
        if isinstance(value, ast.Name):
            if value.id in {"self", "cls"} and caller_class:
                return methods_by_class.get(caller_class, {}).get(callee_name)
            class_qual = classes_by_name.get(value.id)
            if class_qual:
                return methods_by_class.get(class_qual, {}).get(callee_name)
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "super":
            if caller_class:
                for base_name in class_bases.get(caller_class, []):
                    base_qual = classes_by_name.get(base_name)
                    if base_qual:
                        target = methods_by_class.get(base_qual, {}).get(callee_name)
                        if target is not None:
                            return target
    return None


def collect_call_data(path: Path, repo_root: Path) -> CallFileData:
    source = path.read_text(encoding="utf-8", errors="ignore")
    module_name = _module_name_from_path(path, repo_root)
    rel_path = path.relative_to(repo_root).as_posix()
    try:
        tree = ast.parse(source)
    except Exception:
        return CallFileData(path=rel_path, module=module_name, imports={}, call_sites=[])

    parent_map = _build_parent_map(tree)
    imports = _collect_imports(tree, module_name)
    call_sites: list[CallSite] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            caller_qual = _qualname_for_function(node, module_name, parent_map)
            caller_class = _qualname_for_class(node, module_name, parent_map)
            for call in [n for n in ast.walk(node) if isinstance(n, ast.Call)]:
                func = call.func
                if isinstance(func, ast.Name):
                    call_sites.append(
                        CallSite(
                            caller_qualname=caller_qual,
                            caller_class=caller_class,
                            func_name=func.id,
                            base_name=None,
                            lineno=call.lineno,
                        )
                    )
                elif isinstance(func, ast.Attribute):
                    base = _attribute_base(func.value)
                    call_sites.append(
                        CallSite(
                            caller_qualname=caller_qual,
                            caller_class=caller_class,
                            func_name=func.attr,
                            base_name=base,
                            lineno=call.lineno,
                        )
                    )
    return CallFileData(path=rel_path, module=module_name, imports=imports, call_sites=call_sites)


def _module_name_from_path(path: Path, repo_root: Path) -> str:
    rel = path.relative_to(repo_root)
    return ".".join(rel.with_suffix("").parts)


def _collect_imports(tree: ast.AST, module_name: str) -> dict[str, str]:
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                imports[local] = alias.name
        elif isinstance(node, ast.ImportFrom):
            target_module = _resolve_relative_import(module_name, node.module, node.level)
            for alias in node.names:
                local = alias.asname or alias.name
                if target_module:
                    imports[local] = f"{target_module}.{alias.name}"
                else:
                    imports[local] = alias.name
    return imports


def _resolve_relative_import(current_module: str, module: str | None, level: int | None) -> str:
    if not level:
        return module or ""
    parts = current_module.split(".")
    if level > len(parts):
        base = []
    else:
        base = parts[: -level]
    if module:
        base.append(module)
    return ".".join(base)


def _attribute_base(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        current: ast.AST | None = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            return ".".join(reversed(parts))
    return None
