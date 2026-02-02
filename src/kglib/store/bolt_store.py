from __future__ import annotations

import re
from typing import Iterable, List

from kglib.core.models import Edge, Node, Provenance


def safe_label(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
        raise ValueError(f"Invalid label/type: {value}")
    return value


def prov_payload(prov: Provenance | None) -> dict | None:
    if prov is None:
        return None
    return prov.model_dump()


def records_to_graph(records: Iterable) -> List[Node | Edge]:
    nodes: dict[str, Node] = {}
    edges: dict[str, Edge] = {}
    for record in records:
        for key in ("n", "m"):
            node_obj = record.get(key)
            if node_obj is None:
                continue
            node_id = node_obj.get("id")
            if node_id and node_id not in nodes:
                labels = list(node_obj.labels)
                node_type = labels[0] if labels else "Entity"
                prov = node_obj.get("provenance")
                nodes[node_id] = Node(
                    id=node_id,
                    type=node_type,
                    properties={k: v for k, v in dict(node_obj).items() if k != "provenance"},
                    provenance=Provenance(**prov) if isinstance(prov, dict) else None,
                )
        rels = record.get("r")
        if rels is None:
            continue
        for rel in rels:
            rel_id = rel.get("id")
            if not rel_id or rel_id in edges:
                continue
            prov = rel.get("provenance")
            edges[rel_id] = Edge(
                id=rel_id,
                src=rel.start_node.get("id"),
                dst=rel.end_node.get("id"),
                type=rel.type,
                properties={k: v for k, v in dict(rel).items() if k != "provenance"},
                provenance=Provenance(**prov) if isinstance(prov, dict) else None,
            )
    return list(nodes.values()) + list(edges.values())
