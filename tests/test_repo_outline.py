import json

from kglib.repo.outline import FORMAT_VERSION, OutlineConfig, build_repo_outline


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


def test_build_repo_outline_groups_and_deps():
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
        "Module:src/pkg/b/utils.py:src.pkg.b.utils",
        "Module",
        "src.pkg.b.utils",
        "src/pkg/b/utils.py",
    )
    b_bar = _node(
        "Function:src/pkg/b/utils.py:src.pkg.b.utils.bar",
        "Function",
        "src.pkg.b.utils.bar",
        "src/pkg/b/utils.py",
    )

    edges = [
        _edge("CALLS:a.foo->b.bar", "CALLS", a_foo["id"], b_bar["id"]),
        _edge("IMPORTS:a->b", "IMPORTS", a_mod["id"], "pkg.b.utils"),
    ]

    graph = {"nodes": [a_mod, a_foo, b_mod, b_bar], "edges": edges}
    payload = build_repo_outline(graph)

    assert payload["format"] == FORMAT_VERSION

    groups = {group["id"]: group for group in payload["groups"]}
    assert "src/pkg/a" in groups
    assert "src/pkg/b" in groups

    group_a = groups["src/pkg/a"]
    files = {file["path"]: file for file in group_a["files"]}
    assert "src/pkg/a/mod.py" in files
    file_a = files["src/pkg/a/mod.py"]
    assert file_a["module"] == "src.pkg.a.mod"
    symbols = {sym["name"] for sym in file_a.get("symbols", [])}
    assert "src.pkg.a.mod.foo" in symbols

    assert "src/pkg/b" in group_a.get("imports", [])
    assert "src/pkg/b" in group_a.get("calls", [])

    assert payload.get("entry_points")
    assert any(ep["path"] == "src/pkg/a/mod.py" for ep in payload["entry_points"])


def test_build_repo_outline_omits_empty_fields():
    mod = _node(
        "Module:src/pkg/empty.py:src.pkg.empty",
        "Module",
        "src.pkg.empty",
        "src/pkg/empty.py",
    )
    graph = {"nodes": [mod], "edges": []}
    payload = build_repo_outline(graph)

    groups = payload["groups"]
    assert groups
    file_payload = groups[0]["files"][0]
    assert "symbols" not in file_payload
    assert "imports" not in groups[0]
    assert "calls" not in groups[0]


def test_build_repo_outline_respects_max_bytes():
    nodes = []
    edges = []
    mod = _node(
        "Module:src/pkg/a/mod.py:src.pkg.a.mod",
        "Module",
        "src.pkg.a.mod",
        "src/pkg/a/mod.py",
    )
    nodes.append(mod)
    for idx in range(60):
        func = _node(
            f"Function:src/pkg/a/mod.py:src.pkg.a.mod.func_{idx}",
            "Function",
            f"src.pkg.a.mod.func_{idx}",
            "src/pkg/a/mod.py",
        )
        nodes.append(func)
        edges.append(_edge(f"CALLS:mod->func{idx}", "CALLS", mod["id"], func["id"]))

    graph = {"nodes": nodes, "edges": edges}
    cfg = OutlineConfig(max_bytes=400, max_symbols_per_file=60)
    payload = build_repo_outline(graph, config=cfg)
    size = len(json.dumps(payload, separators=(",", ":")))

    assert size <= cfg.max_bytes
