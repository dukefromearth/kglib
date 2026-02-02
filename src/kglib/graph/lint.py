from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List

from kglib.core.models import Edge, Node
from kglib.llm.structured import registered_specs
from kglib.core.schema import Schema


@dataclass
class GraphLintIssue:
    code: str
    message: str
    severity: str = "error"
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class GraphLintResult:
    status: str
    issues: List[GraphLintIssue]
    summary: Dict[str, int] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "issues": [asdict(issue) for issue in self.issues],
            "summary": dict(self.summary),
            "details": dict(self.details),
        }


def lint_graph(
    nodes: Iterable[Node],
    edges: Iterable[Edge],
    schema: Schema | None = None,
    require_node_provenance: bool = False,
    require_edge_provenance: bool = False,
    warn_on_empty_properties: bool = False,
    validate_llm_schema_hashes: bool = False,
    fail_on_llm_schema_mismatch: bool = False,
    fail_on_missing_llm_schema_hash: bool = False,
    include_llm_schema_details: bool = False,
) -> GraphLintResult:
    node_list = list(nodes)
    edge_list = list(edges)

    issues: List[GraphLintIssue] = []
    warnings: List[GraphLintIssue] = []

    node_ids = [node.id for node in node_list]
    edge_ids = [edge.id for edge in edge_list]

    dup_nodes = _duplicates(node_ids)
    if dup_nodes:
        issues.append(
            GraphLintIssue(
                code="duplicate_node_ids",
                message="Duplicate node ids found.",
                details={"count": len(dup_nodes), "ids": sorted(dup_nodes)},
            )
        )

    dup_edges = _duplicates(edge_ids)
    if dup_edges:
        issues.append(
            GraphLintIssue(
                code="duplicate_edge_ids",
                message="Duplicate edge ids found.",
                details={"count": len(dup_edges), "ids": sorted(dup_edges)},
            )
        )

    node_by_id = {node.id: node for node in node_list}
    dangling = [edge for edge in edge_list if edge.src not in node_by_id or edge.dst not in node_by_id]
    if dangling:
        issues.append(
            GraphLintIssue(
                code="dangling_edges",
                message="Edges reference missing nodes.",
                details={"count": len(dangling)},
            )
        )

    if schema is not None:
        errors = []
        errors.extend(schema.validate_nodes(node_list))
        errors.extend(schema.validate_edges(edge_list, node_by_id))
        if errors:
            issues.append(
                GraphLintIssue(
                    code="schema_validation",
                    message="Schema validation failed.",
                    details={"errors": errors},
                )
            )

    if require_node_provenance:
        missing_nodes = [node.id for node in node_list if node.provenance is None]
        if missing_nodes:
            issues.append(
                GraphLintIssue(
                    code="missing_node_provenance",
                    message="Some nodes are missing provenance.",
                    details={"count": len(missing_nodes)},
                )
            )
    else:
        missing_nodes = [node.id for node in node_list if node.provenance is None]
        if missing_nodes:
            warnings.append(
                GraphLintIssue(
                    code="missing_node_provenance",
                    message="Some nodes are missing provenance.",
                    severity="warning",
                    details={"count": len(missing_nodes)},
                )
            )

    if require_edge_provenance:
        missing_edges = [edge.id for edge in edge_list if edge.provenance is None]
        if missing_edges:
            issues.append(
                GraphLintIssue(
                    code="missing_edge_provenance",
                    message="Some edges are missing provenance.",
                    details={"count": len(missing_edges)},
                )
            )
    else:
        missing_edges = [edge.id for edge in edge_list if edge.provenance is None]
        if missing_edges:
            warnings.append(
                GraphLintIssue(
                    code="missing_edge_provenance",
                    message="Some edges are missing provenance.",
                    severity="warning",
                    details={"count": len(missing_edges)},
                )
            )

    if warn_on_empty_properties:
        empty_nodes = [node.id for node in node_list if not node.properties]
        if empty_nodes:
            warnings.append(
                GraphLintIssue(
                    code="empty_node_properties",
                    message="Some nodes have empty properties.",
                    severity="warning",
                    details={"count": len(empty_nodes)},
                )
            )
        empty_edges = [edge.id for edge in edge_list if not edge.properties]
        if empty_edges:
            warnings.append(
                GraphLintIssue(
                    code="empty_edge_properties",
                    message="Some edges have empty properties.",
                    severity="warning",
                    details={"count": len(empty_edges)},
                )
            )

    if validate_llm_schema_hashes:
        from kglib.ingest.extractors import llm_extractor as _llm_extractor  # noqa: F401
        from kglib.ingest.parsers import model_parser as _model_parser  # noqa: F401

        specs = registered_specs()
        expected_hashes = {name: spec.schema_hash() for name, spec in specs.items()}
        mismatched = []
        unknown = []
        missing_hash = []
        for node in node_list:
            schema_name = node.properties.get("llm_schema")
            schema_hash = node.properties.get("llm_schema_hash")
            if not schema_name:
                continue
            expected = expected_hashes.get(str(schema_name))
            if expected is None:
                unknown.append(node.id)
            elif not schema_hash:
                missing_hash.append(node.id)
            elif str(schema_hash) != expected:
                mismatched.append(node.id)
        for edge in edge_list:
            schema_name = edge.properties.get("llm_schema")
            schema_hash = edge.properties.get("llm_schema_hash")
            if not schema_name:
                continue
            expected = expected_hashes.get(str(schema_name))
            if expected is None:
                unknown.append(edge.id)
            elif not schema_hash:
                missing_hash.append(edge.id)
            elif str(schema_hash) != expected:
                mismatched.append(edge.id)
        if unknown:
            warnings.append(
                GraphLintIssue(
                    code="unknown_llm_schema",
                    message="Graph contains unknown LLM schema names.",
                    severity="warning",
                    details={"count": len(unknown)},
                )
            )
        if missing_hash:
            target = issues if fail_on_missing_llm_schema_hash else warnings
            target.append(
                GraphLintIssue(
                    code="missing_llm_schema_hash",
                    message="Graph contains LLM schema names without hashes.",
                    severity="error" if fail_on_missing_llm_schema_hash else "warning",
                    details={"count": len(missing_hash)},
                )
            )
        if mismatched:
            target = issues if fail_on_llm_schema_mismatch else warnings
            target.append(
                GraphLintIssue(
                    code="llm_schema_hash_mismatch",
                    message="Graph contains LLM schema hashes that differ from current specs.",
                    severity="error" if fail_on_llm_schema_mismatch else "warning",
                    details={"count": len(mismatched)},
                )
            )
        if include_llm_schema_details:
            details = {
                "unknown_llm_schema_ids": unknown,
                "missing_llm_schema_hash_ids": missing_hash,
                "llm_schema_hash_mismatch_ids": mismatched,
            }
        else:
            details = {}
    else:
        details = {}

    status = _status_from_issues(issues, warnings)
    summary = {
        "errors": len([issue for issue in issues if issue.severity == "error"]),
        "warnings": len([issue for issue in warnings if issue.severity == "warning"]),
    }
    return GraphLintResult(status=status, issues=issues + warnings, summary=summary, details=details)


def _status_from_issues(errors: List[GraphLintIssue], warnings: List[GraphLintIssue]) -> str:
    if any(issue.severity == "error" for issue in errors):
        return "fail"
    if warnings:
        return "warn"
    return "ok"


def _duplicates(values: List[str]) -> set[str]:
    seen: set[str] = set()
    dupes: set[str] = set()
    for value in values:
        if value in seen:
            dupes.add(value)
        else:
            seen.add(value)
    return dupes
