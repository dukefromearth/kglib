from __future__ import annotations

from typing import Iterable

from kglib.core.schema import Schema

from kglib.core.models import Edge, Node


class ValidationError(Exception):
    pass


def validate_nodes(nodes: Iterable[Node]) -> None:
    for node in nodes:
        if not node.id:
            raise ValidationError("Node id is required")
        if not node.type:
            raise ValidationError("Node type is required")


def validate_edges(edges: Iterable[Edge], nodes_by_id: dict[str, Node] | None = None) -> None:
    for edge in edges:
        if not edge.id:
            raise ValidationError("Edge id is required")
        if not edge.src or not edge.dst:
            raise ValidationError("Edge src and dst are required")
        if not edge.type:
            raise ValidationError("Edge type is required")
        if nodes_by_id is not None:
            if edge.src not in nodes_by_id:
                raise ValidationError(f"Edge {edge.id} src {edge.src} not found")
            if edge.dst not in nodes_by_id:
                raise ValidationError(f"Edge {edge.id} dst {edge.dst} not found")


def validate_schema(nodes: Iterable[Node], edges: Iterable[Edge], schema: Schema | None = None) -> None:
    if schema is None:
        return
    node_list = list(nodes)
    edge_list = list(edges)
    nodes_by_id = {node.id: node for node in node_list}
    errors = []
    errors.extend(schema.validate_nodes(node_list))
    errors.extend(schema.validate_edges(edge_list, nodes_by_id))
    if errors:
        raise ValidationError("; ".join(errors))
