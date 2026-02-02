from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence

from kglib.retrieval.answer import AnswerEntry, AnswerPayload


@dataclass
class LintIssue:
    code: str
    message: str
    severity: str = "error"
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class LintResult:
    status: str
    issues: List[LintIssue]
    summary: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "issues": [asdict(issue) for issue in self.issues],
            "summary": dict(self.summary),
        }


def lint_answer_payload(
    payload: AnswerPayload,
    require_locations: bool = False,
    require_direct: bool = True,
    require_evidence: bool = True,
    min_direct_items: int = 1,
    min_evidence_items: int = 1,
) -> LintResult:
    issues: List[LintIssue] = []
    warnings: List[LintIssue] = []

    if require_direct:
        if not payload.direct_answer or len(payload.direct_answer) < min_direct_items:
            issues.append(
                LintIssue(
                    code="missing_direct_answer",
                    message="Direct answer is missing or below minimum items.",
                    details={"min_direct_items": min_direct_items},
                )
            )

    if require_evidence:
        if not payload.evidence or len(payload.evidence) < min_evidence_items:
            issues.append(
                LintIssue(
                    code="missing_evidence",
                    message="Evidence list is missing or below minimum items.",
                    details={"min_evidence_items": min_evidence_items},
                )
            )

    if require_locations:
        missing = _entries_missing_locations(payload.direct_answer)
        if missing:
            issues.append(
                LintIssue(
                    code="missing_locations",
                    message="Some direct answer entries are missing path/span locations.",
                    details={"missing_count": len(missing)},
                )
            )
        if not payload.locations:
            warnings.append(
                LintIssue(
                    code="empty_locations",
                    message="No locations were extracted from evidence entries.",
                    severity="warning",
                )
            )

    status = _status_from_issues(issues, warnings)
    summary = {
        "errors": len([issue for issue in issues if issue.severity == "error"]),
        "warnings": len([issue for issue in warnings if issue.severity == "warning"]),
    }
    return LintResult(status=status, issues=issues + warnings, summary=summary)


def _status_from_issues(errors: Sequence[LintIssue], warnings: Sequence[LintIssue]) -> str:
    if any(issue.severity == "error" for issue in errors):
        return "fail"
    if warnings:
        return "warn"
    return "ok"


def _entries_missing_locations(entries: Iterable[AnswerEntry]) -> List[AnswerEntry]:
    missing: List[AnswerEntry] = []
    for entry in entries:
        if not entry.path or not entry.span:
            missing.append(entry)
    return missing
