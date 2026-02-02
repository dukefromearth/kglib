import json
from pathlib import Path

from typer.testing import CliRunner

from kglib.cli.main import app


def test_materialize_repo_graph_subgraphs_no_scopes(tmp_path: Path):
    graph_payload = {"repo_sha": "deadbeef", "graph": {"nodes": [], "edges": []}}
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
        ],
    )
    assert result.exit_code != 0
    assert "No scope roots found" in result.stdout


def test_materialize_repo_graph_subgraphs_root_scope(tmp_path: Path):
    mod = {
        "id": "Module:src/pkg/a.py:src.pkg.a",
        "type": "Module",
        "properties": {"name": "src.pkg.a", "qualname": "src.pkg.a", "path": "src/pkg/a.py"},
        "provenance": {"source_id": "src/pkg/a.py", "source_chunk": "1-1", "extractor": "test"},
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
            ".",
        ],
    )
    assert result.exit_code == 0
    out_path = tmp_path / "repo_graph_subgraph_and_reverse_deps.json"
    assert out_path.exists()
