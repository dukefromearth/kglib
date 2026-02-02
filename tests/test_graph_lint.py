from kglib.core.models import Edge, Node
from kglib.core.schema import EdgeTypeSpec, NodeTypeSpec, Schema
from kglib.graph.lint import lint_graph


def test_graph_lint_detects_dangling_edges():
    nodes = [Node(id="A", type="Entity")]
    edges = [Edge(id="E1", src="A", dst="B", type="RELATED")]
    result = lint_graph(nodes, edges)
    assert result.status == "fail"
    assert any(issue.code == "dangling_edges" for issue in result.issues)


def test_graph_lint_schema_errors():
    schema = Schema(
        node_types={"Service": NodeTypeSpec(name="Service", required_properties=["name"])},
        edge_types={
            "DEPENDS_ON": EdgeTypeSpec(name="DEPENDS_ON", allowed_src=["Service"], allowed_dst=["Service"])
        },
    )
    nodes = [Node(id="S1", type="Service", properties={})]
    edges = [Edge(id="E1", src="S1", dst="S1", type="DEPENDS_ON")]
    result = lint_graph(nodes, edges, schema=schema)
    assert result.status == "fail"
    assert any(issue.code == "schema_validation" for issue in result.issues)


def test_graph_lint_warns_on_missing_provenance():
    nodes = [Node(id="A", type="Entity")]
    edges = [Edge(id="E1", src="A", dst="A", type="RELATED")]
    result = lint_graph(nodes, edges)
    assert result.status == "warn"
    assert any(issue.code == "missing_node_provenance" for issue in result.issues)
    assert any(issue.code == "missing_edge_provenance" for issue in result.issues)


def test_graph_lint_flags_schema_hash_mismatch():
    nodes = [
        Node(id="A", type="Entity", properties={"llm_schema": "relation_extraction_v1", "llm_schema_hash": "bad"})
    ]
    edges = []
    result = lint_graph(nodes, edges, validate_llm_schema_hashes=True)
    assert result.status == "warn"
    assert any(issue.code == "llm_schema_hash_mismatch" for issue in result.issues)


def test_graph_lint_flags_missing_schema_hash():
    nodes = [Node(id="A", type="Entity", properties={"llm_schema": "relation_extraction_v1"})]
    edges = []
    result = lint_graph(nodes, edges, validate_llm_schema_hashes=True)
    assert result.status == "warn"
    assert any(issue.code == "missing_llm_schema_hash" for issue in result.issues)


def test_graph_lint_strict_schema_mismatch_fails():
    nodes = [
        Node(id="A", type="Entity", properties={"llm_schema": "relation_extraction_v1", "llm_schema_hash": "bad"})
    ]
    edges = []
    result = lint_graph(
        nodes, edges, validate_llm_schema_hashes=True, fail_on_llm_schema_mismatch=True
    )
    assert result.status == "fail"
    assert any(issue.code == "llm_schema_hash_mismatch" for issue in result.issues)


def test_graph_lint_strict_missing_hash_fails():
    nodes = [Node(id="A", type="Entity", properties={"llm_schema": "relation_extraction_v1"})]
    edges = []
    result = lint_graph(
        nodes,
        edges,
        validate_llm_schema_hashes=True,
        fail_on_missing_llm_schema_hash=True,
    )
    assert result.status == "fail"
    assert any(issue.code == "missing_llm_schema_hash" for issue in result.issues)


def test_graph_lint_schema_details_included():
    nodes = [
        Node(id="A", type="Entity", properties={"llm_schema": "relation_extraction_v1", "llm_schema_hash": "bad"})
    ]
    edges = []
    result = lint_graph(
        nodes,
        edges,
        validate_llm_schema_hashes=True,
        include_llm_schema_details=True,
    )
    assert "llm_schema_hash_mismatch_ids" in result.details
