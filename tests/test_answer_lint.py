from kglib.retrieval.answer import build_answer_payload
from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem, EvidenceSection
from kglib.retrieval.gating import EvidenceAssessment
from kglib.retrieval.intent import QueryIntent
from kglib.retrieval.lint import lint_answer_payload


def _bundle_with_location():
    return EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[
                    EvidenceItem(
                        node_id="A",
                        node_type="Function",
                        name="alpha",
                        path="src/a.py",
                        span="1-2",
                        score=0.9,
                        snippet="",
                    )
                ],
            )
        ]
    )


def test_lint_answer_payload_ok():
    bundle = _bundle_with_location()
    assessment = EvidenceAssessment(status="ok")
    payload = build_answer_payload("query", bundle, assessment, intent=QueryIntent())
    lint = lint_answer_payload(payload, require_locations=True)
    assert lint.status == "ok"


def test_lint_answer_payload_missing_direct():
    bundle = EvidenceBundle(sections=[])
    assessment = EvidenceAssessment(status="ok")
    payload = build_answer_payload("query", bundle, assessment, intent=QueryIntent())
    lint = lint_answer_payload(payload, require_locations=False)
    assert lint.status == "fail"
    assert any(issue.code == "missing_direct_answer" for issue in lint.issues)


def test_lint_answer_payload_missing_locations_warning():
    bundle = EvidenceBundle(
        sections=[
            EvidenceSection(
                title="Definitions",
                items=[
                    EvidenceItem(
                        node_id="A",
                        node_type="Function",
                        name="alpha",
                        path=None,
                        span=None,
                        score=0.9,
                        snippet="",
                    )
                ],
            )
        ]
    )
    assessment = EvidenceAssessment(status="ok")
    payload = build_answer_payload("query", bundle, assessment, intent=QueryIntent())
    lint = lint_answer_payload(payload, require_locations=True)
    assert lint.status == "fail"
    assert any(issue.code == "missing_locations" for issue in lint.issues)
