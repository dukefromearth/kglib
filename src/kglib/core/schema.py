from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from pydantic import BaseModel, Field

from kglib.core.models import Edge, Node


class NodeTypeSpec(BaseModel):
    name: str
    required_properties: List[str] = Field(default_factory=list)
    optional_properties: List[str] = Field(default_factory=list)


class EdgeTypeSpec(BaseModel):
    name: str
    allowed_src: List[str] = Field(default_factory=list)
    allowed_dst: List[str] = Field(default_factory=list)
    required_properties: List[str] = Field(default_factory=list)


class Schema(BaseModel):
    node_types: Dict[str, NodeTypeSpec] = Field(default_factory=dict)
    edge_types: Dict[str, EdgeTypeSpec] = Field(default_factory=dict)

    def validate_nodes(self, nodes: Iterable[Node]) -> List[str]:
        errors: List[str] = []
        for node in nodes:
            spec = self.node_types.get(node.type)
            if not spec:
                continue
            for prop in spec.required_properties:
                if prop not in node.properties:
                    errors.append(f"Node {node.id} missing required property {prop}")
        return errors

    def validate_edges(self, edges: Iterable[Edge], nodes_by_id: Dict[str, Node]) -> List[str]:
        errors: List[str] = []
        for edge in edges:
            spec = self.edge_types.get(edge.type)
            if not spec:
                continue
            src_node = nodes_by_id.get(edge.src)
            dst_node = nodes_by_id.get(edge.dst)
            if src_node is None:
                errors.append(f"Edge {edge.id} src {edge.src} not found")
                continue
            if dst_node is None:
                errors.append(f"Edge {edge.id} dst {edge.dst} not found")
                continue
            if spec.allowed_src and src_node and src_node.type not in spec.allowed_src:
                errors.append(
                    f"Edge {edge.id} source type {src_node.type} not in allowed {spec.allowed_src}"
                )
            if spec.allowed_dst and dst_node and dst_node.type not in spec.allowed_dst:
                errors.append(
                    f"Edge {edge.id} target type {dst_node.type} not in allowed {spec.allowed_dst}"
                )
            for prop in spec.required_properties:
                if prop not in edge.properties:
                    errors.append(f"Edge {edge.id} missing required property {prop}")
        return errors
