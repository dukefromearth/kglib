from kglib.retrieval.answer import build_answer_scaffold, render_answer_scaffold
from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem, EvidenceSection
from kglib.retrieval.gating import EvidenceAssessment
from kglib.retrieval.intent import QueryIntent


def test_answer_scaffold_prefers_definitions():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.9, snippet="")],
            )
        ]
    )
    assessment = EvidenceAssessment(status="ok")
    intent = QueryIntent(require_sections=["definitions"], hints=["definitions"])
    scaffold = build_answer_scaffold("where is alpha", bundle, assessment, intent=intent)
    direct = scaffold.sections[0].lines
    assert direct
    assert "alpha" in direct[0].lower()


def test_answer_scaffold_insufficient_note():
    bundle = EvidenceBundle(sections=[])
    assessment = EvidenceAssessment(status="insufficient", reasons=["insufficient_items"])
    scaffold = build_answer_scaffold("query", bundle, assessment, intent=QueryIntent())
    notes = scaffold.sections[-1].lines
    assert any("insufficient" in line for line in notes)


def test_render_answer_scaffold_lines():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.9, snippet="")],
            )
        ]
    )
    assessment = EvidenceAssessment(status="ok")
    scaffold = build_answer_scaffold("query", bundle, assessment)
    lines = render_answer_scaffold(scaffold)
    assert lines
    assert lines[0].startswith("Direct answer:")


def test_answer_scaffold_auto_filter_hides_empty_usage():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.9, snippet="")],
            )
        ]
    )
    assessment = EvidenceAssessment(status="ok")
    scaffold = build_answer_scaffold(
        "query",
        bundle,
        assessment,
        intent=QueryIntent(),
        auto_filter_sections=True,
    )
    titles = [section.title for section in scaffold.sections]
    assert "How to run / reproduce" not in titles
