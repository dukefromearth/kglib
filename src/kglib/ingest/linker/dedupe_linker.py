from __future__ import annotations

from typing import List

from kglib.core.models import EntityMention


class DedupeLinker:
    def __init__(self) -> None:
        try:
            import dedupe  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "dedupe is required. Install with: pip install 'kglib[entity-resolution]'"
            ) from exc
        self._dedupe = dedupe

    def link(self, entities: List[EntityMention]) -> List[EntityMention]:
        # Placeholder: production use should train dedupe with labeled pairs.
        return entities
