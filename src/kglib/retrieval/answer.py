from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Sequence

from pydantic import BaseModel

from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem, render_evidence_bundle
from kglib.retrieval.gating import EvidenceAssessment
from kglib.retrieval.intent import QueryIntent


@dataclass
class AnswerSection:
    title: str
    lines: List[str] = field(default_factory=list)


@dataclass
class AnswerScaffold:
    query: str
    sections: List[AnswerSection]
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class AnswerEntry(BaseModel):
    text: str
    node_id: str | None = None
    path: str | None = None
    span: str | None = None
    score: float | None = None
    section: str | None = None


class AnswerPayload(BaseModel):
    query: str
    status: str
    direct_answer: List[AnswerEntry]
    evidence: List[AnswerEntry]
    locations: List[str]
    notes: List[str]
    intent: Dict[str, List[str]]
    metadata: Dict[str, object] = {}


def build_answer_scaffold(
    query: str,
    bundle: EvidenceBundle,
    assessment: EvidenceAssessment,
    intent: QueryIntent | None = None,
    max_direct_items: int = 3,
    max_locations: int = 6,
    auto_filter_sections: bool = False,
) -> AnswerScaffold:
    sections: List[AnswerSection] = []
    intent = intent or QueryIntent()
    required = set(intent.require_sections)

    direct_lines = _direct_answer_lines(bundle, required, max_direct_items)
    sections.append(AnswerSection(title="Direct answer", lines=direct_lines or ["Insufficient evidence."]))

    evidence_lines = render_evidence_bundle(bundle, show_scores=True)
    sections.append(AnswerSection(title="Evidence", lines=evidence_lines or ["No evidence gathered."]))

    location_lines = _location_lines(bundle, max_locations=max_locations)
    if not auto_filter_sections or location_lines or "definitions" in required:
        sections.append(AnswerSection(title="Where in code", lines=location_lines or ["No code locations found."]))

    usage_lines = _usage_lines(bundle)
    if not auto_filter_sections or usage_lines or "usage" in required:
        sections.append(AnswerSection(title="How to run / reproduce", lines=usage_lines or ["No run/test hints found."]))

    notes = _notes_lines(assessment, intent)
    sections.append(AnswerSection(title="Notes", lines=notes))

    metadata = {
        "assessment": assessment.to_dict(),
        "intent": {"required_sections": intent.require_sections, "hints": intent.hints},
    }
    return AnswerScaffold(query=query, sections=sections, metadata=metadata)


def build_answer_payload(
    query: str,
    bundle: EvidenceBundle,
    assessment: EvidenceAssessment,
    intent: QueryIntent | None = None,
    max_direct_items: int = 3,
    max_evidence_items: int | None = 12,
) -> AnswerPayload:
    intent = intent or QueryIntent()
    required = set(intent.require_sections)
    direct_items = _direct_answer_items(bundle, required, max_direct_items)
    direct_entries = [_item_to_entry(item, section="direct") for item in direct_items]

    evidence_entries: List[AnswerEntry] = []
    for section in bundle.sections:
        for item in section.items:
            evidence_entries.append(_item_to_entry(item, section=section.title))
    if max_evidence_items is not None and len(evidence_entries) > max_evidence_items:
        evidence_entries = evidence_entries[:max_evidence_items]

    locations = _unique_locations(evidence_entries)
    notes = _notes_lines(assessment, intent)

    return AnswerPayload(
        query=query,
        status=assessment.status,
        direct_answer=direct_entries,
        evidence=evidence_entries,
        locations=locations,
        notes=notes,
        intent={"required_sections": intent.require_sections, "hints": intent.hints},
        metadata={"assessment": assessment.to_dict()},
    )


def answer_payload_schema() -> Dict[str, object]:
    return AnswerPayload.model_json_schema()


def render_answer_scaffold(scaffold: AnswerScaffold) -> List[str]:
    lines: List[str] = []
    for section in scaffold.sections:
        lines.append(f"{section.title}:")
        for line in section.lines:
            lines.append(f"- {line}")
    return lines


def _direct_answer_lines(
    bundle: EvidenceBundle,
    required: set[str],
    max_items: int,
) -> List[str]:
    if not bundle.sections:
        return []
    items = _direct_answer_items(bundle, required, max_items)
    return [_format_item_line(item) for item in items]


def _direct_answer_items(
    bundle: EvidenceBundle,
    required: set[str],
    max_items: int,
) -> List[EvidenceItem]:
    if not bundle.sections:
        return []
    preferred = _pick_preferred_sections(bundle, required)
    items: List[EvidenceItem] = []
    for section in preferred:
        for item in section.items:
            items.append(item)
            if len(items) >= max_items:
                return items
    return items


def _pick_preferred_sections(
    bundle: EvidenceBundle,
    required: set[str],
) -> List:
    if not required:
        return bundle.sections[:1]
    preferred = [section for section in bundle.sections if section.title.lower() in required]
    if preferred:
        return preferred
    return bundle.sections[:1]


def _location_lines(bundle: EvidenceBundle, max_locations: int) -> List[str]:
    lines: List[str] = []
    for item in _iter_items(bundle):
        if item.path and item.span:
            lines.append(f"{item.path}:{item.span}")
        elif item.path:
            lines.append(item.path)
        if len(lines) >= max_locations:
            break
    return lines


def _usage_lines(bundle: EvidenceBundle) -> List[str]:
    lines: List[str] = []
    for section in bundle.sections:
        if section.title.lower() != "usage":
            continue
        for item in section.items:
            if item.path and item.span:
                lines.append(f"See {item.path}:{item.span}")
            elif item.path:
                lines.append(f"See {item.path}")
            else:
                lines.append(item.name)
    return lines


def _notes_lines(assessment: EvidenceAssessment, intent: QueryIntent) -> List[str]:
    lines: List[str] = []
    if assessment.status != "ok":
        reason = ", ".join(assessment.reasons) if assessment.reasons else "unspecified"
        lines.append(f"Evidence insufficient ({reason}).")
    if intent.hints:
        lines.append(f"Intent hints: {', '.join(intent.hints)}.")
    return lines or ["No additional notes."]


def _iter_items(bundle: EvidenceBundle) -> Iterable[EvidenceItem]:
    for section in bundle.sections:
        for item in section.items:
            yield item


def _format_item_line(item: EvidenceItem) -> str:
    location = item.path if item.path else "unknown"
    if item.span:
        location = f"{location}:{item.span}"
    if item.score is not None:
        return f"{item.name} ({item.score:.3f}) @ {location}"
    return f"{item.name} @ {location}"


def _item_to_entry(item: EvidenceItem, section: str | None = None) -> AnswerEntry:
    location = item.path if item.path else None
    span = item.span if item.span else None
    return AnswerEntry(
        text=_format_item_line(item),
        node_id=item.node_id,
        path=location,
        span=span,
        score=item.score,
        section=section,
    )


def _unique_locations(entries: Iterable[AnswerEntry]) -> List[str]:
    seen: set[str] = set()
    locations: List[str] = []
    for entry in entries:
        if entry.path and entry.span:
            loc = f"{entry.path}:{entry.span}"
        elif entry.path:
            loc = entry.path
        else:
            continue
        if loc in seen:
            continue
        seen.add(loc)
        locations.append(loc)
    return locations
