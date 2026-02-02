from pathlib import Path

import pytest

from kglib.repo.subgraph_files import (
    build_subgraph_file,
    build_subgraph_file_from_index,
    build_subgraph_index,
)


def _node(node_id: str, node_type: str, qualname: str, path: str) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "properties": {"name": qualname.split(".")[-1], "qualname": qualname, "path": path},
        "provenance": {"source_id": path, "source_chunk": "1-1", "extractor": "test"},
    }


def test_build_subgraph_file_root_scope_matches_all():
    nodes = [
        _node("Module:src/pkg/a.py:src.pkg.a", "Module", "src.pkg.a", "src/pkg/a.py"),
        _node("Module:lib/x.py:lib.x", "Module", "lib.x", "lib/x.py"),
    ]
    graph = {"nodes": nodes, "edges": []}
    payload = build_subgraph_file(graph, scope_root=".")
    node_ids = {n["id"] for n in payload["graph"]["nodes"]}
    assert node_ids == {n["id"] for n in nodes}


def test_build_subgraph_file_invalid_scope_raises():
    graph = {"nodes": [], "edges": []}
    with pytest.raises(ValueError):
        build_subgraph_file(graph, scope_root="")


def test_build_subgraph_file_from_index_root_scope(tmp_path: Path):
    nodes = [
        _node("Module:src/pkg/a.py:src.pkg.a", "Module", "src.pkg.a", "src/pkg/a.py"),
        _node("Module:lib/x.py:lib.x", "Module", "lib.x", "lib/x.py"),
    ]
    graph = {"nodes": nodes, "edges": []}
    index = build_subgraph_index(graph, scopes=["."])
    payload = build_subgraph_file_from_index(index, scope_root=".", top_n=5)
    node_ids = {n["id"] for n in payload["graph"]["nodes"]}
    assert node_ids == {n["id"] for n in nodes}
