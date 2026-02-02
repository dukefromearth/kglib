from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from pydantic import field_serializer


class Provenance(BaseModel):
    source_id: str
    source_chunk: Optional[str] = None
    extractor: Optional[str] = None
    confidence: Optional[float] = None
    trace_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_serializer("timestamp")
    def _serialize_ts(self, ts: datetime) -> str:
        return ts.isoformat()


class Node(BaseModel):
    id: str
    type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    provenance: Optional[Provenance] = None


class Edge(BaseModel):
    id: str
    src: str
    dst: str
    type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    provenance: Optional[Provenance] = None


class DocumentChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EntityMention(BaseModel):
    text: str
    label: str
    start: Optional[int] = None
    end: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RelationMention(BaseModel):
    src_text: str
    dst_text: str
    relation: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    entities: List[EntityMention] = Field(default_factory=list)
    relations: List[RelationMention] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)
    citations: List[Provenance] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
