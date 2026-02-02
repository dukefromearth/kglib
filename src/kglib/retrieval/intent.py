from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class QueryIntent:
    require_sections: List[str] = field(default_factory=list)
    hints: List[str] = field(default_factory=list)


_DEFINITION_HINTS = {
    "defined",
    "definition",
    "implement",
    "implemented",
    "implementation",
    "class",
    "method",
    "function",
    "where",
    "location",
    "signature",
    "module",
    "file",
}

_USAGE_HINTS = {
    "how",
    "use",
    "usage",
    "example",
    "examples",
    "run",
    "execute",
    "cli",
    "command",
    "test",
    "tests",
}

_DOCS_HINTS = {
    "docs",
    "documentation",
    "readme",
    "guide",
    "explain",
    "overview",
}


def infer_intent(query: str) -> QueryIntent:
    text = query.lower()
    tokens = set(re.findall(r"[A-Za-z0-9_]+", text))

    require_sections: List[str] = []
    hints: List[str] = []

    if _contains_hint(tokens, text, _DEFINITION_HINTS):
        require_sections.append("definitions")
        hints.append("definitions")
    if _contains_hint(tokens, text, _USAGE_HINTS):
        require_sections.append("usage")
        hints.append("usage")
    if _contains_hint(tokens, text, _DOCS_HINTS):
        require_sections.append("docs")
        hints.append("docs")

    return QueryIntent(require_sections=require_sections, hints=hints)


def infer_required_sections(query: str, minimum: Sequence[str] | None = None) -> List[str]:
    intent = infer_intent(query)
    required = list(intent.require_sections)
    if minimum:
        for section in minimum:
            key = _normalize(section)
            if key and key not in required:
                required.append(key)
    return required


def infer_depth(query: str, base: int = 1) -> int:
    depth = max(base, 1)
    intent = infer_intent(query)
    if "usage" in intent.require_sections:
        depth = max(depth, 2)
    if _contains_hint(_tokenize(query), query.lower(), _GRAPH_HINTS):
        depth = max(depth, 2)
    return depth


def _contains_hint(tokens: Iterable[str], text: str, hints: set[str]) -> bool:
    if any(token in hints for token in tokens):
        return True
    return any(hint in text for hint in hints)


def _normalize(value: str) -> str:
    return value.strip().lower()


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+", text.lower()))


_GRAPH_HINTS = {
    "relationship",
    "related",
    "depend",
    "depends",
    "depends on",
    "dependency",
    "impact",
    "affected",
    "connect",
    "connected",
    "neighbor",
    "neighbors",
    "edge",
    "graph",
    "subgraph",
    "lineage",
    "provenance",
    "ownership",
    "calls",
    "callers",
    "called",
}
