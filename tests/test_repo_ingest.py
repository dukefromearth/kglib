from pathlib import Path

from kglib.ingest.repo_ingest import RepoIngestConfig, RepoIngestor
from kglib.store.memory_store import InMemoryGraphStore


def test_repo_ingestor_collects_python_and_markdown(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        """
import math

def foo():
    return math.sqrt(4)
""",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Title\n\nSome text\n", encoding="utf-8")

    store = InMemoryGraphStore()
    ingestor = RepoIngestor(tmp_path, graph_store=store)
    stats = ingestor.ingest()

    nodes = store.iter_nodes()
    node_types = {node.type for node in nodes}
    assert "Function" in node_types
    assert "DocBlock" in node_types
    assert stats.markdown_files == 1
    assert stats.nodes >= stats.doc_blocks

    doc_node = next(node for node in nodes if node.type == "DocBlock")
    assert doc_node.properties.get("path") == "README.md"
    assert isinstance(doc_node.properties.get("line_start"), int)
    assert isinstance(doc_node.properties.get("line_end"), int)
    assert doc_node.provenance is not None
    assert doc_node.provenance.source_id == "README.md"


def test_repo_ingestor_links_doc_blocks(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        """
import math

def foo():
    return 42
""",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        """
# Docs

Use `foo` to return a number.
""",
        encoding="utf-8",
    )

    store = InMemoryGraphStore()
    ingestor = RepoIngestor(tmp_path, graph_store=store)
    stats = ingestor.ingest()

    assert stats.doc_links >= 1
    edges = store.iter_edges()
    doc_edges = [edge for edge in edges if edge.type == "DOCUMENTS"]
    assert doc_edges
    assert any(edge.src.startswith("DocBlock:") for edge in doc_edges)
    assert any("foo" in edge.id for edge in doc_edges)


def test_repo_ingestor_resolves_cross_file_calls(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text(
        """
def foo():
    return 1
""",
        encoding="utf-8",
    )
    (pkg / "b.py").write_text(
        """
from pkg.a import foo

def bar():
    return foo()
""",
        encoding="utf-8",
    )

    store = InMemoryGraphStore()
    config = RepoIngestConfig(resolve_cross_file_calls=True)
    ingestor = RepoIngestor(tmp_path, graph_store=store, config=config)
    stats = ingestor.ingest()

    nodes = store.iter_nodes()
    node_by_qual = {node.properties.get("qualname"): node for node in nodes}
    src = node_by_qual.get("pkg.b.bar")
    dst = node_by_qual.get("pkg.a.foo")
    assert src is not None
    assert dst is not None

    edges = [
        edge
        for edge in store.iter_edges()
        if edge.type == "CALLS" and edge.properties.get("resolution") == "cross_file"
    ]
    assert any(edge.src == src.id and edge.dst == dst.id for edge in edges)
    assert stats.cross_file_calls >= 1


def test_repo_ingestor_uses_doc_extensions(tmp_path: Path):
    (tmp_path / "NOTES.txt").write_text("Some notes\nMore notes\n", encoding="utf-8")
    store = InMemoryGraphStore()
    config = RepoIngestConfig(
        include_python=False,
        include_markdown=True,
        doc_parser="text",
        doc_extensions=(".txt",),
    )
    ingestor = RepoIngestor(tmp_path, graph_store=store, config=config)
    stats = ingestor.ingest()

    nodes = list(store.iter_nodes())
    assert any(node.type == "DocBlock" for node in nodes)
    assert stats.markdown_files == 1


def test_repo_ingestor_can_emit_doc_chunks(tmp_path: Path):
    (tmp_path / "README.md").write_text("# Title\n\nBody\n", encoding="utf-8")
    store = InMemoryGraphStore()
    config = RepoIngestConfig(include_python=False, include_doc_chunks=True)
    ingestor = RepoIngestor(tmp_path, graph_store=store, config=config)
    stats = ingestor.ingest()

    nodes = list(store.iter_nodes())
    assert any(node.type == "DocumentChunk" for node in nodes)
    edges = list(store.iter_edges())
    assert any(edge.type == "CHUNK_OF" for edge in edges)
    assert stats.nodes >= 1
