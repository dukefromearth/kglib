from pathlib import Path

from kglib.repo.subgraph_files import discover_scope_roots


def test_discover_scope_roots_root_package_json_adds_src_scopes(tmp_path: Path):
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    src = tmp_path / "src"
    src.mkdir()
    (src / "index.ts").write_text("export {}", encoding="utf-8")
    internal = src / "internal"
    internal.mkdir()
    (internal / "queue.ts").write_text("export {}", encoding="utf-8")

    scopes = discover_scope_roots(tmp_path)
    assert "src" in scopes
    assert "src/internal" in scopes
    assert "." not in scopes


def test_discover_scope_roots_root_package_json_no_src_keeps_root(tmp_path: Path):
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    scopes = discover_scope_roots(tmp_path)
    assert scopes == ["."]
