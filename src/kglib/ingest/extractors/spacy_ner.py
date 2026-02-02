from __future__ import annotations

from typing import Dict

from kglib.core.models import DocumentChunk, EntityMention, ExtractionResult


class SpacyNERExtractor:
    def __init__(self, model: str = "en_core_web_sm", label_map: Dict[str, str] | None = None) -> None:
        try:
            import spacy  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("spaCy is required. Install with: pip install 'kglib[spacy]'") from exc
        self._nlp = spacy.load(model)
        self._label_map = label_map or {}

    def extract(self, chunks: list[DocumentChunk]) -> ExtractionResult:
        entities: list[EntityMention] = []
        for chunk in chunks:
            doc = self._nlp(chunk.text)
            for ent in doc.ents:
                label = self._label_map.get(ent.label_, ent.label_)
                entities.append(
                    EntityMention(
                        text=ent.text,
                        label=label,
                        start=ent.start_char,
                        end=ent.end_char,
                        metadata={"chunk_id": chunk.id, **chunk.metadata},
                    )
                )
        return ExtractionResult(entities=entities, relations=[])
