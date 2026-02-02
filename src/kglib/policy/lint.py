from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from kglib.core.models import Edge, Node
from kglib.policy.engine import PropertyPolicyConfig


@dataclass(frozen=True)
class PolicyLintIssue:
    level: str
    item_kind: str
    item_id: str
    item_type: str
    tags: tuple[str, ...]
    message: str

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "item_kind": self.item_kind,
            "item_id": self.item_id,
            "item_type": self.item_type,
            "tags": list(self.tags),
            "message": self.message,
        }


@dataclass(frozen=True)
class PolicyLintResult:
    status: str
    issues: list[PolicyLintIssue]
    stats: dict

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "issues": [issue.to_dict() for issue in self.issues],
            "stats": self.stats,
        }


def lint_policy(
    nodes: Iterable[Node],
    edges: Iterable[Edge],
    config: PropertyPolicyConfig,
    sensitive_tags: Sequence[str] = ("pii", "phi"),
) -> PolicyLintResult:
    tag_set = {tag.lower() for tag in sensitive_tags}
    deny_classifications = {value.lower() for value in config.deny_classifications}
    deny_node_types = set(config.deny_node_types)
    deny_edge_types = set(config.deny_edge_types)
    redact_node_props = set(config.redact_node_properties)
    redact_edge_props = set(config.redact_edge_properties)

    issues: list[PolicyLintIssue] = []
    stats = {
        "nodes_total": 0,
        "edges_total": 0,
        "nodes_tagged": 0,
        "edges_tagged": 0,
        "nodes_unprotected": 0,
        "edges_unprotected": 0,
    }

    for node in nodes:
        stats["nodes_total"] += 1
        tags = _classification_tags(node.properties.get(config.classification_key))
        if not tags or not (tags & tag_set):
            continue
        stats["nodes_tagged"] += 1
        if _node_covered(node, tags, deny_node_types, deny_classifications, redact_node_props, config):
            continue
        stats["nodes_unprotected"] += 1
        issues.append(
            PolicyLintIssue(
                level="warn",
                item_kind="node",
                item_id=node.id,
                item_type=node.type,
                tags=tuple(sorted(tags & tag_set)),
                message="Sensitive classification tags are not denied or redacted by policy.",
            )
        )

    for edge in edges:
        stats["edges_total"] += 1
        tags = _classification_tags(edge.properties.get(config.classification_key))
        if not tags or not (tags & tag_set):
            continue
        stats["edges_tagged"] += 1
        if _edge_covered(edge, tags, deny_edge_types, deny_classifications, redact_edge_props, config):
            continue
        stats["edges_unprotected"] += 1
        issues.append(
            PolicyLintIssue(
                level="warn",
                item_kind="edge",
                item_id=edge.id,
                item_type=edge.type,
                tags=tuple(sorted(tags & tag_set)),
                message="Sensitive classification tags are not denied or redacted by policy.",
            )
        )

    status = "ok" if not issues else "warn"
    return PolicyLintResult(status=status, issues=issues, stats=stats)


def _classification_tags(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {tag.strip().lower() for tag in value.split(",") if tag.strip()}
    if isinstance(value, (list, tuple, set)):
        return {str(tag).strip().lower() for tag in value if tag is not None and str(tag).strip()}
    return {str(value).strip().lower()} if str(value).strip() else set()


def _node_covered(
    node: Node,
    tags: set[str],
    deny_node_types: set[str],
    deny_classifications: set[str],
    redact_node_props: set[str],
    config: PropertyPolicyConfig,
) -> bool:
    if node.type in deny_node_types:
        return True
    if tags & deny_classifications:
        return True
    return config.classification_key in redact_node_props


def _edge_covered(
    edge: Edge,
    tags: set[str],
    deny_edge_types: set[str],
    deny_classifications: set[str],
    redact_edge_props: set[str],
    config: PropertyPolicyConfig,
) -> bool:
    if edge.type in deny_edge_types:
        return True
    if tags & deny_classifications:
        return True
    return config.classification_key in redact_edge_props
