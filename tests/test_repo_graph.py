from kglib.core.models import Edge, Node, Provenance
from kglib.repo.graph import RepoGraph


def _node(node_id: str, node_type: str, name: str, qualname: str, path: str, lineno: int) -> Node:
    return Node(
        id=node_id,
        type=node_type,
        properties={
            "name": name,
            "qualname": qualname,
            "path": path,
            "lineno": lineno,
            "end_lineno": lineno + 1,
        },
        provenance=Provenance(source_id=path, source_chunk=f"{lineno}-{lineno + 1}", extractor="test"),
    )


def test_repo_graph_search_and_resolve():
    foo = _node("Function:pkg/mod.py:pkg.mod.foo", "Function", "foo", "pkg.mod.foo", "pkg/mod.py", 10)
    bar = _node("Function:pkg/other.py:pkg.other.bar", "Function", "bar", "pkg.other.bar", "pkg/other.py", 5)
    module = _node("Module:pkg/mod.py:pkg.mod", "Module", "pkg.mod", "pkg.mod", "pkg/mod.py", 1)
    graph = RepoGraph([foo, bar, module], [])

    exact = graph.resolve_symbol("pkg.mod.foo")
    assert exact is not None
    assert exact.id == foo.id

    by_id = graph.resolve_symbol(foo.id)
    assert by_id is not None
    assert by_id.id == foo.id

    hits = graph.search_symbols("foo", k=1)
    assert hits
    assert hits[0].id == foo.id


def test_repo_graph_relationships():
    foo = _node("Function:pkg/mod.py:pkg.mod.foo", "Function", "foo", "pkg.mod.foo", "pkg/mod.py", 10)
    caller = _node(
        "Function:pkg/other.py:pkg.other.call_foo",
        "Function",
        "call_foo",
        "pkg.other.call_foo",
        "pkg/other.py",
        20,
    )
    test_node = _node(
        "Function:tests/test_mod.py:tests.test_mod.test_foo",
        "Function",
        "test_foo",
        "tests.test_mod.test_foo",
        "tests/test_mod.py",
        7,
    )
    example_module = _node(
        "Module:examples/demo.py:examples.demo",
        "Module",
        "examples.demo",
        "examples.demo",
        "examples/demo.py",
        1,
    )
    defining_module = _node(
        "Module:pkg/mod.py:pkg.mod",
        "Module",
        "pkg.mod",
        "pkg.mod",
        "pkg/mod.py",
        1,
    )
    doc_node = _node(
        "DocBlock:README.md:README-0",
        "DocBlock",
        "Docs",
        "README.Docs",
        "README.md",
        1,
    )

    edges = [
        Edge(id="CALLS:caller->foo", src=caller.id, dst=foo.id, type="CALLS", properties={}, provenance=None),
        Edge(
            id="TESTED_BY:foo->test",
            src=foo.id,
            dst=test_node.id,
            type="TESTED_BY",
            properties={},
            provenance=None,
        ),
        Edge(
            id="EXAMPLE_OF:demo->foo",
            src=example_module.id,
            dst=foo.id,
            type="EXAMPLE_OF",
            properties={},
            provenance=None,
        ),
        Edge(
            id="DEFINES:mod->foo",
            src=defining_module.id,
            dst=foo.id,
            type="DEFINES",
            properties={},
            provenance=None,
        ),
        Edge(
            id="DOCUMENTS:doc->foo",
            src=doc_node.id,
            dst=foo.id,
            type="DOCUMENTS",
            properties={"mention": "foo"},
            provenance=None,
        ),
    ]

    graph = RepoGraph([foo, caller, test_node, example_module, defining_module, doc_node], edges)

    callers = graph.get_callers("pkg.mod.foo")
    assert [node.id for node in callers] == [caller.id]

    tests = graph.get_tests(foo.id)
    assert [node.id for node in tests] == [test_node.id]

    examples = graph.get_examples("pkg.mod.foo")
    assert [node.id for node in examples] == [example_module.id]

    definers = graph.get_defining_modules("pkg.mod.foo")
    assert [node.id for node in definers] == [defining_module.id]

    docs = graph.get_docs("pkg.mod.foo")
    assert [node.id for node in docs] == [doc_node.id]


def test_repo_graph_stats_counts():
    nodes = [
        _node("Module:pkg/mod.py:pkg.mod", "Module", "pkg.mod", "pkg.mod", "pkg/mod.py", 1),
        _node("Function:pkg/mod.py:pkg.mod.foo", "Function", "foo", "pkg.mod.foo", "pkg/mod.py", 10),
    ]
    edges = [
        Edge(id="DEFINES:mod->foo", src=nodes[0].id, dst=nodes[1].id, type="DEFINES", properties={}, provenance=None),
    ]
    graph = RepoGraph(nodes, edges)
    stats = graph.stats()
    assert stats["nodes"] == 2
    assert stats["edges"] == 1
    assert stats["node_types"]["Function"] == 1
    assert stats["node_types"]["Module"] == 1
    assert stats["edge_types"]["DEFINES"] == 1


def test_repo_graph_summary_top_counts():
    nodes = [
        _node("Module:pkg/mod.py:pkg.mod", "Module", "pkg.mod", "pkg.mod", "pkg/mod.py", 1),
        _node("Function:pkg/mod.py:pkg.mod.foo", "Function", "foo", "pkg.mod.foo", "pkg/mod.py", 10),
        _node("Function:pkg/mod.py:pkg.mod.bar", "Function", "bar", "pkg.mod.bar", "pkg/mod.py", 20),
    ]
    edges = [
        Edge(id="DEFINES:mod->foo", src=nodes[0].id, dst=nodes[1].id, type="DEFINES", properties={}, provenance=None),
        Edge(id="DEFINES:mod->bar", src=nodes[0].id, dst=nodes[2].id, type="DEFINES", properties={}, provenance=None),
    ]
    graph = RepoGraph(nodes, edges)
    summary = graph.summary(top_n=1)
    assert summary["nodes"] == 3
    assert summary["edges"] == 2
    assert summary["top_node_types"][0]["type"] == "Function"
    assert summary["top_node_types"][0]["count"] == 2
    assert summary["top_edge_types"][0]["type"] == "DEFINES"
