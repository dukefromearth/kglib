from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from kglib.core.models import Edge, Node, RetrievalResult
from kglib.retrieval.intent import QueryIntent


DEFAULT_SECTION_ORDER: Tuple[str, ...] = ("Definitions", "Usage", "Docs", "Other")


@dataclass
class EvidenceItem:
    node_id: str
    node_type: str
    name: str
    path: str | None
    span: str | None
    score: float | None
    snippet: str | None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceSection:
    title: str
    items: List[EvidenceItem] = field(default_factory=list)


@dataclass
class EvidenceParagraph:
    title: str
    items: List[EvidenceItem] = field(default_factory=list)


@dataclass
class EvidenceBundle:
    sections: List[EvidenceSection]
    relation_summary: Dict[str, List[str]] = field(default_factory=dict)
    relation_details: Dict[str, List[str]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_evidence_bundle(
    result: RetrievalResult,
    max_items: int | None = 10,
    max_per_section: int | None = 3,
    max_snippet_len: int = 200,
    include_relations: bool = True,
    include_relation_details: bool = False,
    section_order: Sequence[str] | None = None,
) -> EvidenceBundle:
    nodes = list(result.nodes)
    edges = list(result.edges)
    scores, score_key = _select_score_map(result.metadata or {})

    sections = _build_sections(
        nodes,
        scores,
        max_items=max_items,
        max_per_section=max_per_section,
        max_snippet_len=max_snippet_len,
        section_order=section_order,
    )

    relation_summary: Dict[str, List[str]] = {}
    relation_details: Dict[str, List[str]] = {}
    if include_relations:
        relation_summary = group_relations(nodes, edges)
        if include_relation_details:
            relation_details = relation_evidence(nodes, edges)

    metadata = {
        "score_key": score_key,
        "total_nodes": len(nodes),
        "total_edges": len(edges),
        "max_items": max_items,
        "max_per_section": max_per_section,
    }
    return EvidenceBundle(
        sections=sections,
        relation_summary=relation_summary,
        relation_details=relation_details,
        metadata=metadata,
    )


def build_evidence_paragraphs(
    result: RetrievalResult,
    max_paragraphs: int = 4,
    max_items: int = 4,
    max_snippet_len: int = 200,
    include_docs: bool = True,
    include_usage: bool = True,
    max_items_def: int | None = None,
    max_items_usage: int | None = None,
    max_items_docs: int | None = None,
    max_items_other: int | None = None,
    relation_context: bool = True,
) -> List[EvidenceParagraph]:
    nodes = list(result.nodes)
    edges = list(result.edges)
    scores, _score_key = _select_score_map(result.metadata or {})
    index_map = {node.id: idx for idx, node in enumerate(nodes)}
    node_map = {node.id: node for node in nodes}
    used: set[str] = set()

    def order_nodes(items: Sequence[Node], limit: int | None) -> List[Node]:
        ordered = sorted(
            items,
            key=lambda node: _score_sort_key(node, scores, index_map),
        )
        max_limit = limit if limit is not None else max_items
        return ordered[:max_limit] if max_limit else ordered

    definitions = [node for node in nodes if classify_node(node) == "Definitions"]
    if not definitions and nodes:
        definitions = nodes[:]
    ordered_defs = order_nodes(definitions, max_items_def)
    used.update(node.id for node in ordered_defs)

    usage_nodes: List[Node] = []
    usage_relations: Dict[str, List[Dict[str, Any]]] = {}
    if include_usage and ordered_defs:
        related_ids = _related_node_ids(
            edges,
            {node.id for node in ordered_defs},
            edge_types={"CALLS", "TESTED_BY", "EXAMPLE_OF"},
        )
        usage_nodes = [node_map[node_id] for node_id in related_ids if node_id in node_map and node_id not in used]
        usage_nodes = order_nodes(usage_nodes, max_items_usage)
        used.update(node.id for node in usage_nodes)
        if relation_context:
            usage_relations = _relation_context(
                edges,
                seed_ids={node.id for node in ordered_defs},
                target_ids={node.id for node in usage_nodes},
                edge_types={"CALLS", "TESTED_BY", "EXAMPLE_OF"},
            )

    doc_nodes: List[Node] = []
    doc_relations: Dict[str, List[Dict[str, Any]]] = {}
    if include_docs:
        doc_candidates = [node for node in nodes if classify_node(node) == "Docs" and node.id not in used]
        related_docs = _related_node_ids(
            edges,
            {node.id for node in ordered_defs},
            edge_types={"DOCUMENTS"},
        )
        for node_id in related_docs:
            node = node_map.get(node_id)
            if node and node.id not in used and node not in doc_candidates:
                doc_candidates.append(node)
        doc_nodes = order_nodes(doc_candidates, max_items_docs)
        used.update(node.id for node in doc_nodes)
        if relation_context:
            doc_relations = _relation_context(
                edges,
                seed_ids={node.id for node in ordered_defs},
                target_ids={node.id for node in doc_nodes},
                edge_types={"DOCUMENTS"},
            )

    remaining = [node for node in nodes if node.id not in used]
    other_nodes = order_nodes(remaining, max_items_other)

    paragraphs: List[EvidenceParagraph] = []
    if ordered_defs:
        paragraphs.append(
            EvidenceParagraph(
                title="Definition evidence",
                items=[
                    _node_to_item(node, scores.get(node.id), max_snippet_len=max_snippet_len)
                    for node in ordered_defs
                ],
            )
        )
    if include_usage and usage_nodes:
        paragraphs.append(
            EvidenceParagraph(
                title="Call/test/example evidence",
                items=[
                    _node_to_item(
                        node,
                        scores.get(node.id),
                        max_snippet_len=max_snippet_len,
                        extra=_relation_extra(usage_relations.get(node.id)),
                    )
                    for node in usage_nodes
                ],
            )
        )
    if include_docs and doc_nodes:
        paragraphs.append(
            EvidenceParagraph(
                title="Doc evidence",
                items=[
                    _node_to_item(
                        node,
                        scores.get(node.id),
                        max_snippet_len=max_snippet_len,
                        extra=_relation_extra(doc_relations.get(node.id)),
                    )
                    for node in doc_nodes
                ],
            )
        )
    if other_nodes:
        paragraphs.append(
            EvidenceParagraph(
                title="Other evidence",
                items=[
                    _node_to_item(node, scores.get(node.id), max_snippet_len=max_snippet_len)
                    for node in other_nodes
                ],
            )
        )

    if max_paragraphs and len(paragraphs) > max_paragraphs:
        paragraphs = paragraphs[:max_paragraphs]
    return paragraphs


def build_evidence_paragraphs_for_intent(
    result: RetrievalResult,
    intent: QueryIntent | None,
    max_paragraphs: int = 4,
    base_max_items: int = 4,
    max_snippet_len: int = 200,
) -> List[EvidenceParagraph]:
    intent = intent or QueryIntent()
    hints = set(intent.require_sections) | set(intent.hints)

    max_def = base_max_items + 2 if "definitions" in hints else base_max_items
    max_usage = base_max_items + 2 if "usage" in hints else base_max_items
    max_docs = base_max_items if "docs" in hints else max(2, base_max_items - 1)

    include_usage = "usage" in hints
    include_docs = "docs" in hints or not ("definitions" in hints and "usage" not in hints)

    return build_evidence_paragraphs(
        result,
        max_paragraphs=max_paragraphs,
        max_items=base_max_items,
        max_snippet_len=max_snippet_len,
        include_docs=include_docs,
        include_usage=include_usage,
        max_items_def=max_def,
        max_items_usage=max_usage,
        max_items_docs=max_docs,
    )


def render_evidence_bundle(
    bundle: EvidenceBundle,
    show_scores: bool = True,
    max_snippet_len: int = 140,
) -> List[str]:
    lines: List[str] = []
    for section in bundle.sections:
        lines.append(f"[{section.title}]")
        for item in section.items:
            score_str = f" score={item.score:.3f}" if show_scores and item.score is not None else ""
            location = _format_location(item)
            snippet = _format_snippet(item.snippet, max_snippet_len=max_snippet_len)
            lines.append(f"- {item.name}{score_str} @ {location}{snippet}")
    return lines


def render_evidence_paragraphs(
    paragraphs: Sequence[EvidenceParagraph],
    show_scores: bool = True,
    max_snippet_len: int = 140,
    show_relations: bool = True,
) -> List[str]:
    lines: List[str] = []
    for paragraph in paragraphs:
        lines.append(f"[{paragraph.title}]")
        for item in paragraph.items:
            score_str = f" score={item.score:.3f}" if show_scores and item.score is not None else ""
            location = _format_location(item)
            snippet = _format_snippet(item.snippet, max_snippet_len=max_snippet_len)
            relation_str = ""
            if show_relations:
                relation_str = _format_relations(item.extra.get("relations"))
            lines.append(f"- {item.name}{score_str} @ {location}{relation_str}{snippet}")
    return lines


def group_relations(nodes: List[Node], edges: List[Edge]) -> Dict[str, List[str]]:
    by_id = {n.id: n for n in nodes}
    grouped: Dict[str, List[str]] = {}
    for edge in edges:
        src = by_id.get(edge.src)
        dst = by_id.get(edge.dst)
        if not src or not dst:
            continue
        key = edge.type
        grouped.setdefault(key, []).append(f"{_node_label(src)} -> {_node_label(dst)}")
    return grouped


def relation_evidence(nodes: List[Node], edges: List[Edge]) -> Dict[str, List[str]]:
    by_id = {n.id: n for n in nodes}
    rels: Dict[str, List[str]] = {}
    for edge in edges:
        src = by_id.get(edge.src)
        dst = by_id.get(edge.dst)
        if not src or not dst:
            continue
        desc = f"{edge.type}: {_node_label(src)} -> {_node_label(dst)}"
        rels.setdefault(edge.type, []).append(desc)
    return rels


def _build_sections(
    nodes: Sequence[Node],
    scores: Mapping[str, float],
    max_items: int | None,
    max_per_section: int | None,
    max_snippet_len: int,
    section_order: Sequence[str] | None,
) -> List[EvidenceSection]:
    order = list(section_order or DEFAULT_SECTION_ORDER)
    index_map = {node.id: idx for idx, node in enumerate(nodes)}
    buckets: Dict[str, List[Node]] = {}
    for node in nodes:
        bucket = classify_node(node)
        buckets.setdefault(bucket, []).append(node)
        if bucket not in order:
            order.append(bucket)

    sections: List[EvidenceSection] = []
    remaining = max_items
    for title in order:
        if remaining is not None and remaining <= 0:
            break
        bucket_nodes = buckets.get(title) or []
        if not bucket_nodes:
            continue
        ordered = sorted(
            bucket_nodes,
            key=lambda node: _score_sort_key(node, scores, index_map),
        )
        if max_per_section is not None:
            ordered = ordered[:max_per_section]
        if remaining is not None:
            ordered = ordered[:remaining]
        items = [
            _node_to_item(node, scores.get(node.id), max_snippet_len=max_snippet_len)
            for node in ordered
        ]
        if items:
            sections.append(EvidenceSection(title=title, items=items))
            if remaining is not None:
                remaining -= len(items)
    return sections


def _score_sort_key(node: Node, scores: Mapping[str, float], index_map: Mapping[str, int]) -> Tuple[int, float, int]:
    score = scores.get(node.id)
    if score is None:
        return (1, 0.0, index_map.get(node.id, 0))
    return (0, -score, index_map.get(node.id, 0))


def _select_score_map(metadata: Mapping[str, Any]) -> Tuple[Dict[str, float], str | None]:
    for key in ("rerank_scores", "scores", "vector_scores", "lexical_scores"):
        scores = _coerce_score_map(metadata.get(key))
        if scores:
            return scores, key
    return {}, None


def _coerce_score_map(raw) -> Dict[str, float]:
    if raw is None:
        return {}
    items: Iterable[Tuple[Any, Any]]
    if isinstance(raw, Mapping):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                items.append((item[0], item[1]))
    else:
        return {}
    scores: Dict[str, float] = {}
    for key, value in items:
        if key is None:
            continue
        try:
            score = float(value)
        except Exception:
            continue
        scores[str(key)] = score
    return scores


def _node_to_item(
    node: Node,
    score: float | None,
    max_snippet_len: int,
    extra: Dict[str, Any] | None = None,
) -> EvidenceItem:
    name = _node_label(node)
    path, span = _node_location(node)
    snippet = _node_snippet(node, max_len=max_snippet_len)
    extra_data: Dict[str, Any] = dict(extra or {})
    qualname = node.properties.get("qualname")
    signature = node.properties.get("signature")
    if qualname:
        extra_data["qualname"] = qualname
    if signature:
        extra_data["signature"] = signature
    return EvidenceItem(
        node_id=node.id,
        node_type=node.type,
        name=name,
        path=path,
        span=span,
        score=score,
        snippet=snippet,
        extra=extra_data,
    )


def _node_label(node: Node) -> str:
    for key in ("name", "title", "qualname"):
        value = node.properties.get(key)
        if value:
            return str(value)
    return node.id


def _node_location(node: Node) -> Tuple[str | None, str | None]:
    path = None
    span = None
    if node.provenance:
        if node.provenance.source_id:
            path = node.provenance.source_id
        if node.provenance.source_chunk:
            span = node.provenance.source_chunk
    if not path:
        path_val = node.properties.get("path")
        path = str(path_val) if path_val else None
    if not span:
        start = node.properties.get("lineno")
        end = node.properties.get("end_lineno")
        if start is not None:
            span = f"{start}-{end or start}"
    return path, span


def _node_snippet(node: Node, max_len: int) -> str | None:
    for key in ("snippet", "text", "doc"):
        value = node.properties.get(key)
        if value:
            snippet = str(value).replace("\n", " ").strip()
            return snippet[:max_len]
    return None


def _related_node_ids(
    edges: Sequence[Edge],
    seed_ids: set[str],
    edge_types: set[str],
) -> List[str]:
    related: List[str] = []
    for edge in edges:
        if edge.type not in edge_types:
            continue
        if edge.src in seed_ids and edge.dst not in seed_ids:
            related.append(edge.dst)
        elif edge.dst in seed_ids and edge.src not in seed_ids:
            related.append(edge.src)
    return related


def _relation_context(
    edges: Sequence[Edge],
    seed_ids: set[str],
    target_ids: set[str],
    edge_types: set[str],
) -> Dict[str, List[Dict[str, Any]]]:
    context: Dict[str, List[Dict[str, Any]]] = {}
    for edge in edges:
        if edge.type not in edge_types:
            continue
        if edge.src in seed_ids and edge.dst in target_ids:
            context.setdefault(edge.dst, []).append(_edge_relation_payload(edge, edge.src, edge.dst))
        elif edge.dst in seed_ids and edge.src in target_ids:
            context.setdefault(edge.src, []).append(_edge_relation_payload(edge, edge.dst, edge.src))
    return context


def _edge_relation_payload(edge: Edge, src: str, dst: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"type": edge.type, "src": src, "dst": dst}
    prov = edge.provenance
    if prov and (prov.source_id or prov.source_chunk or prov.trace_id):
        payload["provenance"] = {
            "source_id": prov.source_id,
            "source_chunk": prov.source_chunk,
        }
        if prov.trace_id:
            payload["provenance"]["trace_id"] = prov.trace_id
    return payload


def _relation_extra(relations: List[Dict[str, Any]] | None) -> Dict[str, Any]:
    if not relations:
        return {}
    return {"relations": relations}


def _format_location(item: EvidenceItem) -> str:
    if item.path and item.span:
        return f"{item.path}:{item.span}"
    if item.path:
        return item.path
    if item.span:
        return item.span
    return "unknown"


def _format_snippet(snippet: str | None, max_snippet_len: int) -> str:
    if not snippet:
        return ""
    clean = snippet.replace("\n", " ").strip()
    if len(clean) > max_snippet_len:
        clean = clean[:max_snippet_len]
    return f" | {clean}"


def _format_relations(relations: object) -> str:
    if not relations or not isinstance(relations, list):
        return ""
    first = relations[0] if relations else None
    if not isinstance(first, dict):
        return ""
    rel_type = first.get("type")
    if not rel_type:
        return ""
    prov = first.get("provenance") or {}
    prov_path = prov.get("source_id")
    prov_span = prov.get("source_chunk")
    if prov_path and prov_span:
        return f" via {rel_type}@{prov_path}:{prov_span}"
    return f" via {rel_type}"


def classify_node(node: Node) -> str:
    node_type = node.type
    path = str(node.properties.get("path") or "")
    norm_path = path.replace("\\", "/").lower()
    name = str(node.properties.get("name") or "").lower()

    if node_type == "DocBlock" or norm_path.endswith(".md"):
        return "Docs"
    if "tests" in norm_path.split("/") or name.startswith("test_") or node_type == "TestCase":
        return "Usage"
    if "examples" in norm_path.split("/") or node_type in {"ExampleScript", "CLICommand"}:
        return "Usage"
    if node_type in {"Function", "Method", "Class", "Module"}:
        return "Definitions"
    return "Other"
