import json
from pathlib import Path

from typer.testing import CliRunner

from kglib.cli.main import app


def test_materialize_repo_graph_subgraphs_writes_files(tmp_path: Path):
    # Minimal graph with a single scope.
    scope = "src/pkg/a"
    mod = {
        "id": "Module:src/pkg/a/mod.py:src.pkg.a.mod",
        "type": "Module",
        "properties": {"name": "src.pkg.a.mod", "qualname": "src.pkg.a.mod", "path": "src/pkg/a/mod.py"},
        "provenance": {"source_id": "src/pkg/a/mod.py", "source_chunk": "1-1", "extractor": "test"},
    }
    graph_payload = {"repo_sha": "deadbeef", "graph": {"nodes": [mod], "edges": []}}

    graph_json = tmp_path / "repo_graph.json"
    graph_json.write_text(json.dumps(graph_payload), encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "materialize-repo-graph-subgraphs",
            "--graph-json",
            str(graph_json),
            "--repo-root",
            str(tmp_path),
            "--scopes",
            scope,
        ],
    )
    assert result.exit_code == 0

    out_path = tmp_path / scope / "repo_graph_subgraph_and_reverse_deps.json"
    assert out_path.exists()

    out = json.loads(out_path.read_text(encoding="utf-8"))
    assert out["scope_root"] == scope
    assert out["repo_sha"] == "deadbeef"
