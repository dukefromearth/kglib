from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from kglib.core.models import Edge, Node, Provenance

BACKTICK_RE = re.compile(r"`([^`]+)`")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\.]*")
TRIM_CHARS = "()[]{}.,:;"


@dataclass(frozen=True)
class DocLinkConfig:
    max_links_per_block: int = 8
    min_token_len: int = 3
    include_heading: bool = True


def link_doc_blocks(
    doc_nodes: Iterable[Node],
    symbol_nodes: Iterable[Node],
    config: DocLinkConfig | None = None,
) -> List[Edge]:
    cfg = config or DocLinkConfig()
    symbol_index = _build_symbol_index(symbol_nodes)
    edges: List[Edge] = []
    for doc in doc_nodes:
        text = str(doc.properties.get("text") or "")
        heading = str(doc.properties.get("heading") or "")
        mentions = _extract_mentions(text)
        if cfg.include_heading and heading:
            mentions.extend(_extract_heading_mentions(heading))
        if not mentions:
            continue
        added = 0
        seen: set[str] = set()
        for mention in mentions:
            if len(mention) < cfg.min_token_len:
                continue
            targets = symbol_index.get(mention)
            if not targets:
                continue
            for target in targets:
                edge_id = f"DOCUMENTS:{doc.id}->{target.id}"
                if edge_id in seen:
                    continue
                seen.add(edge_id)
                edges.append(
                    Edge(
                        id=edge_id,
                        src=doc.id,
                        dst=target.id,
                        type="DOCUMENTS",
                        properties={"mention": mention},
                        provenance=_doc_prov(doc),
                    )
                )
                added += 1
                if cfg.max_links_per_block and added >= cfg.max_links_per_block:
                    break
            if cfg.max_links_per_block and added >= cfg.max_links_per_block:
                break
    return edges


def _build_symbol_index(symbol_nodes: Iterable[Node]) -> dict[str, list[Node]]:
    index: dict[str, list[Node]] = {}
    for node in symbol_nodes:
        for key in (node.properties.get("qualname"), node.properties.get("name")):
            if not key:
                continue
            key_str = str(key)
            index.setdefault(key_str, []).append(node)
    return index


def _extract_mentions(text: str) -> List[str]:
    mentions: List[str] = []
    for match in BACKTICK_RE.findall(text):
        for token in TOKEN_RE.findall(match):
            cleaned = _clean_token(token)
            if cleaned:
                mentions.append(cleaned)
    return mentions


def _extract_heading_mentions(heading: str) -> List[str]:
    mentions: List[str] = []
    for token in TOKEN_RE.findall(heading):
        cleaned = _clean_token(token)
        if cleaned:
            mentions.append(cleaned)
    return mentions


def _clean_token(token: str) -> str:
    cleaned = token.strip(TRIM_CHARS)
    if cleaned.endswith("()"):
        cleaned = cleaned[:-2]
    return cleaned


def _doc_prov(doc: Node) -> Provenance | None:
    if doc.provenance is None:
        return None
    return Provenance(
        source_id=doc.provenance.source_id,
        source_chunk=doc.provenance.source_chunk,
        extractor="DocLinker",
        confidence=doc.provenance.confidence,
        trace_id=doc.provenance.trace_id,
        metadata=dict(doc.provenance.metadata or {}),
    )
