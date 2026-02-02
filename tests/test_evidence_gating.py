from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem, EvidenceSection
from kglib.retrieval.gating import EvidenceGate, assess_evidence


def test_assess_evidence_min_items():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.5, snippet="")],
            )
        ]
    )
    assessment = assess_evidence(bundle, min_items=2)
    assert assessment.status == "insufficient"
    assert "insufficient_items" in assessment.reasons


def test_assess_evidence_required_sections():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.5, snippet="")],
            )
        ]
    )
    assessment = assess_evidence(bundle, required_sections=["Docs"])
    assert assessment.status == "insufficient"
    assert "missing_sections" in assessment.reasons


def test_assess_evidence_min_score():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path="src/a.py", span="1-2", score=0.1, snippet="")],
            )
        ]
    )
    assessment = assess_evidence(bundle, min_score=0.5)
    assert assessment.status == "insufficient"
    assert "low_score" in assessment.reasons


def test_assess_evidence_requires_provenance():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[EvidenceItem(node_id="A", node_type="Function", name="alpha", path=None, span=None, score=0.5, snippet="")],
            )
        ]
    )
    gate = EvidenceGate(min_items=1, require_provenance=True)
    assessment = gate.assess(bundle)
    assert assessment.status == "insufficient"
    assert "missing_provenance" in assessment.reasons
