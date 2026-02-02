from __future__ import annotations

from pathlib import Path
from typing import List

from kglib.core.models import Edge, Node, Provenance

TEST_PREFIX = "test_"
EXAMPLE_DIR_TOKENS = {"examples"}


def detect_tests_examples(path: Path, nodes: List[Node], repo_root: Path) -> List[Edge]:
    edges: List[Edge] = []
    is_test_file = path.name.startswith(TEST_PREFIX) or "tests" in path.parts
    is_example_file = any(tok in path.parts for tok in EXAMPLE_DIR_TOKENS)

    if not (is_test_file or is_example_file):
        return edges

    # Map name -> node id for quick lookup
    name_to_id = {n.properties.get("name"): n.id for n in nodes}

    def prov() -> Provenance:
        return Provenance(
            source_id=str(path.relative_to(repo_root)),
            source_chunk="",
            extractor="TestExampleDetector",
            confidence=1.0,
        )

    # For tests, link test nodes to symbols in same file by naming heuristic
    if is_test_file:
        for n in nodes:
            if n.properties.get("name", "").startswith(TEST_PREFIX):
                target_name = n.properties.get("name", "")[len(TEST_PREFIX) :]
                target_id = name_to_id.get(target_name)
                if target_id:
                    edges.append(
                        Edge(
                            id=f"TESTED_BY:{target_id}->{n.id}",
                            src=target_id,
                            dst=n.id,
                            type="TESTED_BY",
                            properties={},
                            provenance=prov(),
                        )
                    )

    # For examples, connect the file node to a placeholder edge EXAMPLE_OF for each definition in file
    if is_example_file:
        file_node_id = None
        for n in nodes:
            if n.type == "Module":
                file_node_id = n.id
                break
        if file_node_id:
            for n in nodes:
                if n.type in {"Function", "Method", "Class"}:
                    edges.append(
                        Edge(
                            id=f"EXAMPLE_OF:{file_node_id}->{n.id}",
                            src=file_node_id,
                            dst=n.id,
                            type="EXAMPLE_OF",
                            properties={},
                            provenance=prov(),
                        )
                    )

    return edges
