from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Iterable, List
from time import perf_counter

from kglib.core.models import DocumentChunk, Edge, EntityMention, ExtractionResult, Node, Provenance
from kglib.core.schema import Schema
from kglib.core.validation import validate_edges, validate_nodes, validate_schema
from kglib.ingest.extractors.base import Extractor
from kglib.ingest.linker.base import EntityLinker
from kglib.ingest.parsers.base import Parser
from kglib.observability.ingest import (
    IngestTelemetry,
    infer_parse_status,
    infer_parser_info,
    infer_truncated,
    infer_schema_issues,
)
from kglib.observability.tracing import NullTracer, Tracer
from kglib.store.base import GraphStore


class IngestPipeline:
    def __init__(
        self,
        parser: Parser,
        extractor: Extractor,
        linker: EntityLinker,
        graph_store: GraphStore,
        schema: Schema | None = None,
        synthesize_entities: bool = True,
        include_chunk_nodes: bool = False,
        link_chunk_mentions: bool = True,
        telemetry: IngestTelemetry | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._parser = parser
        self._extractor = extractor
        self._linker = linker
        self._graph_store = graph_store
        self._schema = schema
        self._synthesize_entities = synthesize_entities
        self._include_chunk_nodes = include_chunk_nodes
        self._link_chunk_mentions = link_chunk_mentions
        self._telemetry = telemetry
        self._tracer = tracer or NullTracer()

    def ingest_path(self, path: str | Path, trace_id: str | None = None):
        parse_start = perf_counter()
        try:
            with self._tracer.span("ingest.parse", {"path": str(path), "trace_id": trace_id}):
                chunks = self._parser.parse(path)
        except Exception as exc:
            duration_ms = (perf_counter() - parse_start) * 1000.0
            if self._telemetry:
                info = infer_parser_info(self._parser, [])
                self._telemetry.record_parse(
                    path=str(path),
                    parser=info["parser"],
                    status="error",
                    duration_ms=duration_ms,
                    chunk_count=0,
                    truncated=False,
                    llm_provider=info.get("llm_provider"),
                    llm_model=info.get("llm_model"),
                    trace_id=trace_id,
                    success=False,
                    error=str(exc),
                )
            raise
        duration_ms = (perf_counter() - parse_start) * 1000.0
        if self._telemetry:
            info = infer_parser_info(self._parser, chunks)
            status = infer_parse_status(chunks)
            schema_mismatch, schema_missing, schema_unknown = infer_schema_issues(chunks)
            self._telemetry.record_parse(
                path=str(path),
                parser=info["parser"],
                status=status,
                duration_ms=duration_ms,
                chunk_count=len(chunks),
                truncated=infer_truncated(chunks),
                llm_schema_mismatch=schema_mismatch,
                llm_schema_missing=schema_missing,
                llm_schema_unknown=schema_unknown,
                llm_provider=info.get("llm_provider"),
                llm_model=info.get("llm_model"),
                trace_id=trace_id,
            )
        with self._tracer.span("ingest.extract", {"path": str(path), "trace_id": trace_id}):
            extraction = self._extractor.extract(chunks)
        entities = list(extraction.entities)
        if self._synthesize_entities and not entities and extraction.relations:
            entities = _synthesize_entities_from_relations(extraction.relations)
        with self._tracer.span("ingest.link", {"path": str(path), "trace_id": trace_id}):
            entities = self._linker.link(entities)
        with self._tracer.span("ingest.transform", {"path": str(path), "trace_id": trace_id}):
            nodes = self._to_nodes(
                entities, chunks, extractor_name=self._extractor.__class__.__name__, trace_id=trace_id
            )
            edges = self._to_edges(
                extraction.relations,
                nodes,
                chunks,
                extractor_name=self._extractor.__class__.__name__,
                trace_id=trace_id,
            )
        if self._include_chunk_nodes:
            chunk_nodes, chunk_map = self._chunk_nodes(
                chunks, parser_name=self._parser.__class__.__name__, trace_id=trace_id
            )
            if self._link_chunk_mentions:
                edges.extend(self._chunk_mentions(nodes, chunk_map, trace_id=trace_id))
            nodes = chunk_nodes + nodes
        with self._tracer.span("ingest.validate", {"path": str(path), "trace_id": trace_id}):
            validate_nodes(nodes)
        nodes_by_id = {node.id: node for node in nodes}
        validate_edges(edges, nodes_by_id=nodes_by_id)
        validate_schema(nodes, edges, self._schema)
        with self._tracer.span("ingest.write", {"path": str(path), "trace_id": trace_id}):
            self._graph_store.upsert_nodes(nodes)
            self._graph_store.upsert_edges(edges)
        return nodes, edges

    def _to_nodes(
        self,
        entities: Iterable[EntityMention],
        chunks: List[DocumentChunk],
        extractor_name: str,
        trace_id: str | None = None,
    ) -> List[Node]:
        nodes: List[Node] = []
        for ent in entities:
            node_id = _stable_id(ent.label, ent.text)
            prov = Provenance(
                source_id=ent.metadata.get("source_id") or _infer_source_id(chunks, ent),
                source_chunk=ent.metadata.get("chunk_id"),
                extractor=extractor_name,
                confidence=ent.metadata.get("confidence"),
                trace_id=trace_id,
            )
            properties = {"name": ent.text, **ent.metadata}
            schema_name = ent.metadata.get("schema")
            schema_hash = ent.metadata.get("schema_hash")
            if schema_name:
                properties["llm_schema"] = schema_name
            if schema_hash:
                properties["llm_schema_hash"] = schema_hash
            nodes.append(
                Node(
                    id=node_id,
                    type=ent.label,
                    properties=properties,
                    provenance=prov,
                )
            )
        return nodes

    def _to_edges(
        self,
        relations,
        nodes: List[Node],
        chunks: List[DocumentChunk],
        extractor_name: str,
        trace_id: str | None = None,
    ) -> List[Edge]:
        node_map = {node.properties.get("name"): node for node in nodes}
        chunk_sources = {chunk.id: chunk.metadata.get("source_id", chunk.id) for chunk in chunks}
        edges: List[Edge] = []
        for rel in relations:
            src = node_map.get(rel.src_text)
            dst = node_map.get(rel.dst_text)
            if not src or not dst:
                continue
            edge_id = _stable_id(rel.relation, f"{src.id}->{dst.id}")
            source_id = rel.metadata.get("source_id") or chunk_sources.get(rel.metadata.get("chunk_id")) or "unknown"
            properties = dict(rel.metadata)
            schema_name = rel.metadata.get("schema")
            schema_hash = rel.metadata.get("schema_hash")
            if schema_name:
                properties["llm_schema"] = schema_name
            if schema_hash:
                properties["llm_schema_hash"] = schema_hash
            edges.append(
                Edge(
                    id=edge_id,
                    src=src.id,
                    dst=dst.id,
                    type=rel.relation,
                    properties=properties,
                    provenance=Provenance(
                        source_id=source_id,
                        source_chunk=rel.metadata.get("chunk_id"),
                        extractor=extractor_name,
                        trace_id=trace_id,
                    ),
                )
            )
        return edges

    def _chunk_nodes(
        self, chunks: List[DocumentChunk], parser_name: str, trace_id: str | None = None
    ) -> tuple[List[Node], dict[str, Node]]:
        nodes: List[Node] = []
        chunk_map: dict[str, Node] = {}
        for chunk in chunks:
            metadata = dict(chunk.metadata or {})
            source_id = metadata.get("source_id") or "unknown"
            source_chunk = _chunk_source_span(metadata, chunk.id)
            properties = {"text": chunk.text, **metadata}
            schema_name = metadata.get("llm_schema") or metadata.get("schema")
            schema_hash = metadata.get("llm_schema_hash") or metadata.get("schema_hash")
            if schema_name:
                properties["llm_schema"] = schema_name
            if schema_hash:
                properties["llm_schema_hash"] = schema_hash
            if "name" not in properties:
                properties["name"] = metadata.get("heading") or chunk.id
            nodes.append(
                Node(
                    id=_chunk_node_id(source_id, chunk.id),
                    type="DocumentChunk",
                    properties=properties,
                    provenance=Provenance(
                        source_id=source_id,
                        source_chunk=source_chunk,
                        extractor=parser_name,
                        trace_id=trace_id,
                    ),
                )
            )
            chunk_map[str(chunk.id)] = nodes[-1]
        return nodes, chunk_map

    def _chunk_mentions(
        self,
        entity_nodes: List[Node],
        chunk_map: dict[str, Node],
        trace_id: str | None = None,
    ) -> List[Edge]:
        edges: List[Edge] = []
        seen: set[str] = set()
        for node in entity_nodes:
            chunk_id = node.properties.get("chunk_id")
            if not chunk_id:
                continue
            chunk_node = chunk_map.get(str(chunk_id))
            if chunk_node is None:
                continue
            edge_id = f"MENTIONS:{chunk_node.id}->{node.id}"
            if edge_id in seen:
                continue
            seen.add(edge_id)
            prov = chunk_node.provenance
            edges.append(
                Edge(
                    id=edge_id,
                    src=chunk_node.id,
                    dst=node.id,
                    type="MENTIONS",
                    properties={
                        "chunk_id": str(chunk_id),
                        "mention": node.properties.get("name"),
                    },
                    provenance=Provenance(
                        source_id=prov.source_id if prov else "unknown",
                        source_chunk=prov.source_chunk if prov else None,
                        extractor="ChunkLinker",
                        confidence=prov.confidence if prov else None,
                        trace_id=trace_id or (prov.trace_id if prov else None),
                    ),
                )
            )
        return edges


def _stable_id(prefix: str, text: str) -> str:
    safe = "".join(ch for ch in text if ch.isalnum() or ch in ("_", "-", ":"))
    return f"{prefix}:{safe}"


def _chunk_source_span(metadata: dict, chunk_id: str) -> str:
    line_start = metadata.get("line_start")
    line_end = metadata.get("line_end")
    if line_start is not None and line_end is not None:
        return f"{line_start}-{line_end}"
    return str(metadata.get("chunk_id") or chunk_id)


def _chunk_node_id(source_id: str, chunk_id: str) -> str:
    digest = sha256(f"{source_id}:{chunk_id}".encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"Chunk:{digest}"


def _infer_source_id(chunks: List[DocumentChunk], ent: EntityMention) -> str:
    for chunk in chunks:
        if chunk.id == ent.metadata.get("chunk_id"):
            return chunk.metadata.get("source_id", chunk.id)
    return "unknown"


def _synthesize_entities_from_relations(relations) -> List[EntityMention]:
    seen: set[tuple[str, str]] = set()
    entities: List[EntityMention] = []
    for rel in relations:
        source_id = rel.metadata.get("source_id")
        chunk_id = rel.metadata.get("chunk_id")
        for text in (rel.src_text, rel.dst_text):
            key = ("Entity", text)
            if key in seen:
                continue
            seen.add(key)
            entities.append(
                EntityMention(
                    text=text,
                    label="Entity",
                    metadata={
                        "chunk_id": chunk_id,
                        "source_id": source_id,
                        "synthetic": True,
                    },
                )
            )
    return entities

