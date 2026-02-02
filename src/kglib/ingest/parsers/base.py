from __future__ import annotations

from pathlib import Path
from typing import Protocol

from kglib.core.models import DocumentChunk


class Parser(Protocol):
    def parse(self, path: str | Path) -> list[DocumentChunk]: ...
