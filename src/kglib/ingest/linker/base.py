from __future__ import annotations

from typing import Protocol

from kglib.core.models import EntityMention


class EntityLinker(Protocol):
    def link(self, entities: list[EntityMention]) -> list[EntityMention]: ...
