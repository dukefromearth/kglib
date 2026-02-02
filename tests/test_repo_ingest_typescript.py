from pathlib import Path

from kglib.ingest.repo_ingest import RepoIngestConfig, RepoIngestor
from kglib.store.memory_store import InMemoryGraphStore


def test_repo_ingestor_resolves_typescript_cross_file_calls(tmp_path: Path):
    (tmp_path / "a.ts").write_text(
        """
export function foo() {
  return 1;
}
""",
        encoding="utf-8",
    )
    (tmp_path / "b.ts").write_text(
        """
import { foo } from "./a";

export function bar() {
  return foo();
}
""",
        encoding="utf-8",
    )

    store = InMemoryGraphStore()
    config = RepoIngestConfig(
        include_python=False,
        include_markdown=False,
        include_typescript=True,
        resolve_cross_file_calls=True,
    )
    ingestor = RepoIngestor(tmp_path, graph_store=store, config=config)
    stats = ingestor.ingest()

    node_by_qual = {node.properties.get("qualname"): node for node in store.iter_nodes()}
    src = node_by_qual.get("b.bar")
    dst = node_by_qual.get("a.foo")
    assert src is not None
    assert dst is not None

    edges = [
        edge
        for edge in store.iter_edges()
        if edge.type == "CALLS" and edge.properties.get("resolution") == "cross_file"
    ]
    assert any(edge.src == src.id and edge.dst == dst.id for edge in edges)
    assert stats.typescript_files == 2
