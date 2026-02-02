from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.evidence import (
    EvidenceItem,
    EvidenceParagraph,
    build_evidence_bundle,
    build_evidence_paragraphs,
    build_evidence_paragraphs_for_intent,
    classify_node,
    render_evidence_bundle,
    render_evidence_paragraphs,
)
from kglib.retrieval.intent import QueryIntent


def test_build_evidence_bundle_sections_order_and_scores():
    node_def = Node(id="A", type="Function", properties={"name": "alpha", "path": "src/foo.py"})
    node_test = Node(id="T", type="Function", properties={"name": "test_alpha", "path": "tests/test_alpha.py"})
    node_doc = Node(
        id="D",
        type="DocBlock",
        properties={"name": "readme", "path": "README.md", "text": "docs"},
    )
    result = RetrievalResult(
        nodes=[node_def, node_test, node_doc],
        edges=[],
        metadata={"scores": {"A": 0.9, "T": 0.8, "D": 0.5}},
    )
    bundle = build_evidence_bundle(result, max_items=3, max_per_section=1)
    titles = [section.title for section in bundle.sections]
    assert titles == ["Definitions", "Usage", "Docs"]
    assert bundle.sections[0].items[0].node_id == "A"
    assert bundle.sections[1].items[0].node_id == "T"


def test_build_evidence_bundle_respects_max_items():
    node_def = Node(id="A", type="Function", properties={"name": "alpha", "path": "src/foo.py"})
    node_test = Node(id="T", type="Function", properties={"name": "test_alpha", "path": "tests/test_alpha.py"})
    node_doc = Node(id="D", type="DocBlock", properties={"name": "readme", "path": "README.md"})
    result = RetrievalResult(nodes=[node_def, node_test, node_doc], edges=[], metadata={})
    bundle = build_evidence_bundle(result, max_items=2, max_per_section=1)
    items = [item for section in bundle.sections for item in section.items]
    assert len(items) == 2


def test_build_evidence_bundle_relations():
    node_a = Node(id="A", type="Function", properties={"name": "alpha"})
    node_b = Node(id="B", type="Function", properties={"name": "beta"})
    edge = Edge(id="E1", src="A", dst="B", type="CALLS")
    result = RetrievalResult(nodes=[node_a, node_b], edges=[edge], metadata={})
    bundle = build_evidence_bundle(
        result,
        max_items=None,
        include_relations=True,
        include_relation_details=True,
    )
    assert bundle.relation_summary["CALLS"] == ["alpha -> beta"]
    assert bundle.relation_details["CALLS"][0].startswith("CALLS:")


def test_classify_node_uses_usage_bucket():
    node_test = Node(id="T", type="Function", properties={"name": "test_alpha", "path": "tests/test_alpha.py"})
    assert classify_node(node_test) == "Usage"


def test_render_evidence_bundle_lines():
    node_def = Node(id="A", type="Function", properties={"name": "alpha", "path": "src/foo.py"})
    result = RetrievalResult(nodes=[node_def], edges=[], metadata={})
    bundle = build_evidence_bundle(result, max_items=1, max_per_section=1)
    lines = render_evidence_bundle(bundle, show_scores=False)
    assert lines
    assert lines[0].startswith("[Definitions]")


def test_build_evidence_paragraphs_groups_related_nodes():
    node_def = Node(id="A", type="Function", properties={"name": "alpha", "path": "src/foo.py"})
    node_test = Node(id="T", type="Function", properties={"name": "test_alpha", "path": "tests/test_alpha.py"})
    edge = Edge(id="E1", src="A", dst="T", type="TESTED_BY")
    result = RetrievalResult(nodes=[node_def, node_test], edges=[edge], metadata={"scores": {"A": 0.9}})
    paragraphs = build_evidence_paragraphs(result, max_paragraphs=4, max_items=4)
    titles = [p.title for p in paragraphs]
    assert "Definition evidence" in titles
    assert "Call/test/example evidence" in titles


def test_build_evidence_paragraphs_for_intent_skips_usage_when_unhinted():
    node_def = Node(id="A", type="Function", properties={"name": "alpha", "path": "src/foo.py"})
    node_test = Node(id="T", type="Function", properties={"name": "test_alpha", "path": "tests/test_alpha.py"})
    edge = Edge(id="E1", src="A", dst="T", type="TESTED_BY")
    result = RetrievalResult(nodes=[node_def, node_test], edges=[edge], metadata={})
    intent = QueryIntent(require_sections=["definitions"], hints=["definitions"])
    paragraphs = build_evidence_paragraphs_for_intent(result, intent=intent)
    titles = [p.title for p in paragraphs]
    assert "Call/test/example evidence" not in titles


def test_render_evidence_paragraphs_includes_relations():
    item = EvidenceItem(
        node_id="A",
        node_type="Function",
        name="alpha",
        path="src/a.py",
        span="1-2",
        score=None,
        snippet="",
        extra={"relations": [{"type": "CALLS", "provenance": {"source_id": "src/a.py", "source_chunk": "10-12"}}]},
    )
    paragraphs = [EvidenceParagraph(title="Call/test/example evidence", items=[item])]
    lines = render_evidence_paragraphs(paragraphs, show_scores=False)
    assert any("via CALLS@src/a.py:10-12" in line for line in lines)
