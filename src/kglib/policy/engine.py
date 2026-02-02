from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kglib.core.models import Edge, Node


class PolicyViolation(Exception):
    pass


class PolicyEngine(Protocol):
    def check_read_node(self, node: Node) -> bool: ...

    def check_read_edge(self, edge: Edge, src: Node | None = None, dst: Node | None = None) -> bool: ...

    def check_write_node(self, node: Node) -> bool: ...

    def check_write_edge(self, edge: Edge) -> bool: ...

    def redact_node(self, node: Node) -> Node: ...

    def redact_edge(self, edge: Edge) -> Edge: ...


class AllowAllPolicy:
    def check_read_node(self, node: Node) -> bool:
        return True

    def check_read_edge(self, edge: Edge, src: Node | None = None, dst: Node | None = None) -> bool:
        return True

    def check_write_node(self, node: Node) -> bool:
        return True

    def check_write_edge(self, edge: Edge) -> bool:
        return True

    def redact_node(self, node: Node) -> Node:
        return node

    def redact_edge(self, edge: Edge) -> Edge:
        return edge


@dataclass(frozen=True)
class PropertyPolicyConfig:
    deny_node_types: tuple[str, ...] = ()
    deny_edge_types: tuple[str, ...] = ()
    classification_key: str = "classification"
    deny_classifications: tuple[str, ...] = ()
    redact_node_properties: tuple[str, ...] = ()
    redact_edge_properties: tuple[str, ...] = ()
    redact_value: str | None = None


class PropertyPolicyEngine:
    def __init__(self, config: PropertyPolicyConfig | None = None) -> None:
        self._config = config or PropertyPolicyConfig()
        self._deny_node_types = set(self._config.deny_node_types)
        self._deny_edge_types = set(self._config.deny_edge_types)
        self._deny_classifications = {value.lower() for value in self._config.deny_classifications}
        self._class_key = self._config.classification_key
        self._redact_node_props = set(self._config.redact_node_properties)
        self._redact_edge_props = set(self._config.redact_edge_properties)
        self._redact_value = self._config.redact_value

    def check_read_node(self, node: Node) -> bool:
        if node.type in self._deny_node_types:
            return False
        if self._deny_classifications and _classification_denied(node.properties, self._class_key, self._deny_classifications):
            return False
        return True

    def check_read_edge(self, edge: Edge, src: Node | None = None, dst: Node | None = None) -> bool:
        if edge.type in self._deny_edge_types:
            return False
        if self._deny_classifications and _classification_denied(edge.properties, self._class_key, self._deny_classifications):
            return False
        if src is not None and not self.check_read_node(src):
            return False
        if dst is not None and not self.check_read_node(dst):
            return False
        return True

    def check_write_node(self, node: Node) -> bool:
        return self.check_read_node(node)

    def check_write_edge(self, edge: Edge) -> bool:
        if edge.type in self._deny_edge_types:
            return False
        if self._deny_classifications and _classification_denied(edge.properties, self._class_key, self._deny_classifications):
            return False
        return True

    def redact_node(self, node: Node) -> Node:
        if not self._redact_node_props:
            return node
        return _redact_node(node, self._redact_node_props, self._redact_value)

    def redact_edge(self, edge: Edge) -> Edge:
        if not self._redact_edge_props:
            return edge
        return _redact_edge(edge, self._redact_edge_props, self._redact_value)


def _classification_denied(props: dict, key: str, denied: set[str]) -> bool:
    value = props.get(key)
    if value is None:
        return False
    tags = _normalize_tags(value)
    return bool(tags & denied)


def _normalize_tags(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value.lower()}
    if isinstance(value, (list, tuple, set)):
        return {str(item).lower() for item in value if item is not None}
    return {str(value).lower()}


def _redact_node(node: Node, redact_props: set[str], redact_value: str | None) -> Node:
    redacted = node.model_copy(deep=True)
    props = dict(redacted.properties)
    for key in redact_props:
        if key not in props:
            continue
        if redact_value is None:
            props.pop(key, None)
        else:
            props[key] = redact_value
    redacted.properties = props
    return redacted


def _redact_edge(edge: Edge, redact_props: set[str], redact_value: str | None) -> Edge:
    redacted = edge.model_copy(deep=True)
    props = dict(redacted.properties)
    for key in redact_props:
        if key not in props:
            continue
        if redact_value is None:
            props.pop(key, None)
        else:
            props[key] = redact_value
    redacted.properties = props
    return redacted
