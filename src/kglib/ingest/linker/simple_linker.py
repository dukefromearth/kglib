from __future__ import annotations

from difflib import SequenceMatcher

from kglib.core.models import EntityMention


class SimpleFuzzyLinker:
    def __init__(self, threshold: float = 0.9) -> None:
        self._threshold = threshold
        self._use_rapidfuzz = False
        try:
            from rapidfuzz import fuzz  # type: ignore
        except Exception:
            self._fuzz = None
        else:
            self._fuzz = fuzz
            self._use_rapidfuzz = True

    def link(self, entities: list[EntityMention]) -> list[EntityMention]:
        # Minimal local linker: collapse near-duplicate entity strings.
        canonical: list[EntityMention] = []
        for ent in entities:
            matched = False
            for canon in canonical:
                if _similar(ent.text, canon.text, self._use_rapidfuzz, self._fuzz) >= self._threshold and ent.label == canon.label:
                    matched = True
                    break
            if not matched:
                canonical.append(ent)
        return canonical


def _similar(a: str, b: str, use_rapidfuzz: bool, fuzz) -> float:
    if use_rapidfuzz and fuzz is not None:
        return fuzz.ratio(a, b) / 100.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()
