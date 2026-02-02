from __future__ import annotations

from typing import List

from kglib.core.models import EntityMention


class SplinkLinker:
    def __init__(self) -> None:
        try:
            import splink  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "splink is required. Install with: pip install 'kglib[entity-resolution]'"
            ) from exc
        self._splink = splink

    def link(self, entities: List[EntityMention]) -> List[EntityMention]:
        # Placeholder: production use should build a Splink model with attributes.
        # For beta, return entities unchanged to avoid surprise merges.
        return entities
