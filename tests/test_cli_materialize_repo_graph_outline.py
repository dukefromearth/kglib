import json
from pathlib import Path

from typer.testing import CliRunner

from kglib.cli.main import app


def _node(node_id: str, node_type: str, qualname: str, path: str) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "properties": {
            "name": qualname.split(".")[-1],
            "qualname": qualname,
            "path": path,
        },
        "provenance": {"source_id": path, "source_chunk": "1-1", "extractor": "test"},
    }


def test_materialize_repo_graph_outline_writes_file(tmp_path: Path):
    mod = _node(
        "Module:src/pkg/a/mod.py:src.pkg.a.mod",
        "Module",
        "src.pkg.a.mod",
        "src/pkg/a/mod.py",
    )
    func = _node(
        "Function:src/pkg/a/mod.py:src.pkg.a.mod.foo",
        "Function",
        "src.pkg.a.mod.foo",
        "src/pkg/a/mod.py",
    )
    graph_payload = {"repo_sha": "deadbeef", "graph": {"nodes": [mod, func], "edges": []}}

    graph_json = tmp_path / "repo_graph.json"
    graph_json.write_text(json.dumps(graph_payload), encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "materialize-repo-graph-outline",
            "--graph-json",
            str(graph_json),
            "--repo-root",
            str(tmp_path),
            "--max-bytes",
            "800",
        ],
    )
    assert result.exit_code == 0

    out_path = tmp_path / "repo_graph_outline.json"
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["format"] == "kglib.repo_graph.outline.v1"
