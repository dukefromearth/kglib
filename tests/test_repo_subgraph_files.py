from kglib.repo.subgraph_files import build_subgraph_file


def _node(node_id: str, node_type: str, qualname: str, path: str) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "properties": {
            "name": qualname.split(".")[-1],
            "qualname": qualname,
            "path": path,
            "lineno": 1,
            "end_lineno": 2,
            "snippet": "SHOULD_BE_DROPPED",
            "doc": "SHOULD_BE_DROPPED",
        },
        "provenance": {"source_id": path, "source_chunk": "1-2", "extractor": "test"},
    }


def _edge(edge_id: str, edge_type: str, src: str, dst: str) -> dict:
    return {
        "id": edge_id,
        "src": src,
        "dst": dst,
        "type": edge_type,
        "properties": {},
        "provenance": None,
    }


def test_build_subgraph_file_includes_local_graph_and_reverse_deps():
    # Two scopes: src/pkg/a and src/pkg/b
    a_mod = _node(
        "Module:src/pkg/a/mod.py:src.pkg.a.mod",
        "Module",
        "src.pkg.a.mod",
        "src/pkg/a/mod.py",
    )
    a_foo = _node(
        "Function:src/pkg/a/mod.py:src.pkg.a.mod.foo",
        "Function",
        "src.pkg.a.mod.foo",
        "src/pkg/a/mod.py",
    )
    b_mod = _node(
        "Module:src/pkg/b/mod.py:src.pkg.b.mod",
        "Module",
        "src.pkg.b.mod",
        "src/pkg/b/mod.py",
    )
    b_bar = _node(
        "Function:src/pkg/b/mod.py:src.pkg.b.mod.bar",
        "Function",
        "src.pkg.b.mod.bar",
        "src/pkg/b/mod.py",
    )

    edges = [
        _edge("DEFINES:a->foo", "DEFINES", a_mod["id"], a_foo["id"]),
        _edge("DEFINES:b->bar", "DEFINES", b_mod["id"], b_bar["id"]),
        # b imports a (note: import string is without leading 'src.')
        _edge("IMPORTS:b->a", "IMPORTS", b_mod["id"], "pkg.a.mod"),
        # b calls a
        _edge("CALLS:b.bar->a.foo", "CALLS", b_bar["id"], a_foo["id"]),
    ]

    graph = {"nodes": [a_mod, a_foo, b_mod, b_bar], "edges": edges}
    scopes = ["src/pkg/a", "src/pkg/b"]

    payload = build_subgraph_file(graph, scope_root="src/pkg/a", scopes=scopes, top_n=10)

    # Local graph contains only a's nodes and edges whose src is in scope a.
    node_ids = {n["id"] for n in payload["graph"]["nodes"]}
    assert a_mod["id"] in node_ids
    assert a_foo["id"] in node_ids
    assert b_mod["id"] not in node_ids
    assert b_bar["id"] not in node_ids

    edge_ids = {e["id"] for e in payload["graph"]["edges"]}
    assert "DEFINES:a->foo" in edge_ids
    assert "CALLS:b.bar->a.foo" not in edge_ids  # assigned to scope b (src outside)

    # Sanitization removes snippet/doc fields.
    for n in payload["graph"]["nodes"]:
        props = n.get("properties") or {}
        assert "snippet" not in props
        assert "doc" not in props

    # Reverse deps should show inbound IMPORTS and CALLS from b.
    rev_imports = payload["reverse_deps"]["imports"]
    rev_calls = payload["reverse_deps"]["calls"]
    assert rev_imports["total"] == 1
    assert rev_calls["total"] == 1

    importer_paths = {item["path"] for item in rev_imports["by_file"]}
    caller_paths = {item["path"] for item in rev_calls["by_file"]}
    assert "src/pkg/b/mod.py" in importer_paths
    assert "src/pkg/b/mod.py" in caller_paths
