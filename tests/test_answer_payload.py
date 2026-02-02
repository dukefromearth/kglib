from kglib.retrieval.answer import AnswerEntry, AnswerPayload, answer_payload_schema, build_answer_payload
from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem, EvidenceSection
from kglib.retrieval.gating import EvidenceAssessment
from kglib.retrieval.intent import QueryIntent


def test_build_answer_payload_basic():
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
    payload = build_answer_payload("where is alpha", bundle, assessment, intent=intent, max_direct_items=1)
    assert isinstance(payload, AnswerPayload)
    assert payload.status == "ok"
    assert payload.direct_answer
    assert payload.direct_answer[0].node_id == "A"
    assert payload.locations == ["src/a.py:1-2"]


def test_answer_payload_schema_contains_fields():
    schema = answer_payload_schema()
    assert "properties" in schema
    assert "direct_answer" in schema["properties"]


def test_answer_entry_text_contains_location():
    entry = AnswerEntry(text="alpha @ src/a.py:1-2", node_id="A", path="src/a.py", span="1-2")
    assert "src/a.py" in entry.text
