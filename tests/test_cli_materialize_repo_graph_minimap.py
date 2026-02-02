import json
from pathlib import Path

from typer.testing import CliRunner

from kglib.cli.main import app


def test_materialize_repo_graph_minimap_without_graph_json(tmp_path: Path):
    (tmp_path / "alpha").mkdir()
    (tmp_path / "beta").mkdir()

    (tmp_path / "alpha" / "a.py").write_text(
        """
def foo():
    return 1
""",
        encoding="utf-8",
    )
    (tmp_path / "beta" / "b.py").write_text(
        """
from alpha.a import foo

def bar():
    return foo()
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "materialize-repo-graph-minimap",
            "--repo-root",
            str(tmp_path),
            "--max-bytes",
            "500000",
            "--no-include-typescript",
        ],
    )
    assert result.exit_code == 0

    out_path = tmp_path / "repo_graph_minimap.json"
    assert out_path.exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["format"] == "kglib.repo_graph.minimap.v1"

    groups = {group["id"]: group for group in payload["groups"]}
    assert "beta" in groups
    beta_files = {item["path"]: item for item in groups["beta"]["files"]}
    assert "beta/b.py" in beta_files
    assert "alpha" in beta_files["beta/b.py"].get("imports_groups", [])
    assert "alpha" in beta_files["beta/b.py"].get("calls_groups", [])
