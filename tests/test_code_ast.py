from pathlib import Path

from kglib.ingest.code_ast import SymbolExtractor


def test_ast_extractor_defines_and_calls(tmp_path: Path):
    """Ensure the AST extractor emits definitions and call edges."""
    src = tmp_path / "example.py"
    src.write_text(
        """
import math

def foo():
    bar()


def bar():
    return math.sqrt(4)
"""
    )
    extractor = SymbolExtractor(tmp_path)
    nodes, edges = extractor.extract_file(src)

    node_ids = {n.id for n in nodes}
    assert any("example.foo" in nid for nid in node_ids)
    assert any(e.type == "CALLS" for e in edges)


def test_ast_extractor_resolves_method_calls_by_class(tmp_path: Path):
    src = tmp_path / "example.py"
    src.write_text(
        """
class A:
    def foo(self):
        return 1

    def bar(self):
        return self.foo()


class B:
    def foo(self):
        return 2

    def bar(self):
        return self.foo()
"""
    )
    extractor = SymbolExtractor(tmp_path)
    nodes, edges = extractor.extract_file(src)

    qual_to_id = {n.properties.get("qualname"): n.id for n in nodes}
    calls = {(e.src, e.dst) for e in edges if e.type == "CALLS"}

    assert (qual_to_id.get("example.A.bar"), qual_to_id.get("example.A.foo")) in calls
    assert (qual_to_id.get("example.B.bar"), qual_to_id.get("example.B.foo")) in calls


def test_ast_extractor_resolves_super_calls(tmp_path: Path):
    src = tmp_path / "example.py"
    src.write_text(
        """
class Base:
    def foo(self):
        return 1


class Child(Base):
    def bar(self):
        return super().foo()
"""
    )
    extractor = SymbolExtractor(tmp_path)
    nodes, edges = extractor.extract_file(src)

    qual_to_id = {n.properties.get("qualname"): n.id for n in nodes}
    calls = {(e.src, e.dst) for e in edges if e.type == "CALLS"}

    assert (qual_to_id.get("example.Child.bar"), qual_to_id.get("example.Base.foo")) in calls
