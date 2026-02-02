from kglib.repo.minimap import FORMAT_VERSION, build_repo_minimap


def _node(node_id: str, node_type: str, qualname: str, path: str) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "properties": {
            "name": qualname.split(".")[-1],
            "qualname": qualname,
            "path": path,
        },
        "provenance": {"source_id": path, "source_chunk": "1-1", "extractor": "test"},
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


def test_build_repo_minimap_includes_file_inventory_and_group_deps():
    a_mod = _node(
        "Module:src/pkg_a/a.py:src.pkg_a.a",
        "Module",
        "src.pkg_a.a",
        "src/pkg_a/a.py",
    )
    a_foo = _node(
        "Function:src/pkg_a/a.py:src.pkg_a.a.foo",
        "Function",
        "src.pkg_a.a.foo",
        "src/pkg_a/a.py",
    )
    b_mod = _node(
        "Module:src/pkg_b/b.py:src.pkg_b.b",
        "Module",
        "src.pkg_b.b",
        "src/pkg_b/b.py",
    )
    b_bar = _node(
        "Function:src/pkg_b/b.py:src.pkg_b.b.bar",
        "Function",
        "src.pkg_b.b.bar",
        "src/pkg_b/b.py",
    )

    edges = [
        _edge("IMPORTS:a->b", "IMPORTS", a_mod["id"], "pkg_b.b"),
        _edge("CALLS:a.foo->b.bar", "CALLS", a_foo["id"], b_bar["id"]),
    ]
    graph = {"nodes": [a_mod, a_foo, b_mod, b_bar], "edges": edges}

    payload = build_repo_minimap(graph)
    assert payload["format"] == FORMAT_VERSION

    groups = {group["id"]: group for group in payload["groups"]}
    assert "src/pkg_a" in groups
    assert "src/pkg_b" in groups

    group_a_files = {item["path"]: item for item in groups["src/pkg_a"]["files"]}
    assert "src/pkg_a/a.py" in group_a_files
    assert group_a_files["src/pkg_a/a.py"]["imports_groups"] == ["src/pkg_b"]
    assert group_a_files["src/pkg_a/a.py"]["calls_groups"] == ["src/pkg_b"]

    group_b_files = {item["path"]: item for item in groups["src/pkg_b"]["files"]}
    assert "src/pkg_b/b.py" in group_b_files
