from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from kglib.retrieval.evidence import EvidenceBundle, EvidenceItem


@dataclass
class EvidenceAssessment:
    status: str
    reasons: list[str] = field(default_factory=list)
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class EvidenceGate:
    min_items: int | None = 1
    required_sections: Sequence[str] | None = None
    min_score: float | None = None
    require_provenance: bool = False

    def assess(self, bundle: EvidenceBundle) -> EvidenceAssessment:
        return assess_evidence(
            bundle,
            min_items=self.min_items,
            required_sections=self.required_sections,
            min_score=self.min_score,
            require_provenance=self.require_provenance,
        )


def assess_evidence(
    bundle: EvidenceBundle,
    min_items: int | None = 1,
    required_sections: Sequence[str] | None = None,
    min_score: float | None = None,
    require_provenance: bool = False,
) -> EvidenceAssessment:
    items = _flatten_items(bundle)
    items_with_loc = [item for item in items if _has_location(item)]
    scored_items = items_with_loc if require_provenance else items
    if scored_items:
        max_score = max(item.score or 0.0 for item in scored_items)
    else:
        max_score = 0.0

    reasons: list[str] = []

    effective_items = items_with_loc if require_provenance else items
    if min_items is not None and min_items > 0 and len(effective_items) < min_items:
        reasons.append("insufficient_items")
        if require_provenance and items and not items_with_loc:
            reasons.append("missing_provenance")

    missing_sections = _missing_sections(bundle, required_sections, require_provenance)
    if missing_sections:
        reasons.append("missing_sections")

    if min_score is not None and max_score < min_score:
        reasons.append("low_score")

    status = "ok" if not reasons else "insufficient"
    details = {
        "total_items": len(items),
        "items_with_provenance": len(items_with_loc),
        "required_sections": list(required_sections or []),
        "missing_sections": missing_sections,
        "min_items": min_items,
        "min_score": min_score,
        "max_score": max_score,
        "require_provenance": require_provenance,
    }
    return EvidenceAssessment(status=status, reasons=reasons, details=details)


def _flatten_items(bundle: EvidenceBundle) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for section in bundle.sections:
        items.extend(section.items)
    return items


def _has_location(item: EvidenceItem) -> bool:
    return bool(item.path) and bool(item.span)


def _missing_sections(
    bundle: EvidenceBundle,
    required_sections: Sequence[str] | None,
    require_provenance: bool,
) -> list[str]:
    if not required_sections:
        return []
    normalized_required = [normalize_section_name(name) for name in required_sections if name.strip()]
    available = {}
    for section in bundle.sections:
        key = normalize_section_name(section.title)
        if require_provenance:
            count = sum(1 for item in section.items if _has_location(item))
        else:
            count = len(section.items)
        available[key] = count
    missing = [name for name in normalized_required if available.get(name, 0) <= 0]
    return missing


def normalize_section_name(name: str) -> str:
    return name.strip().lower()
