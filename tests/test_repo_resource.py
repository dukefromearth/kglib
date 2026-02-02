from pathlib import Path

import pytest

from kglib.resources.repo_resource import (
    RepoResourceConfig,
    parse_repo_uri,
    parse_snapshot_uri,
    read_repo_resource,
    read_repo_snapshot,
)


def test_parse_repo_uri_with_fragment():
    rel_path, start, end = parse_repo_uri("repo:///src/app.py#L10-L20")
    assert rel_path == "src/app.py"
    assert (start, end) == (10, 20)


def test_parse_repo_uri_with_query_override():
    rel_path, start, end = parse_repo_uri("repo:///src/app.py?start=3&end=5#L1-L2")
    assert rel_path == "src/app.py"
    assert (start, end) == (3, 5)


def test_read_repo_resource_allows_path(tmp_path: Path):
    path = tmp_path / "src" / "app.py"
    path.parent.mkdir()
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    uri = "repo:///src/app.py#L1-L2"
    cfg = RepoResourceConfig(allow_paths=("src/*",))
    resource = read_repo_resource(uri, repo_root=tmp_path, config=cfg)
    assert resource.rel_path == "src/app.py"
    assert resource.slice.text == "one\ntwo"
    assert resource.provenance.repo_root == str(tmp_path.resolve())
    assert resource.provenance.generated_at


def test_read_repo_resource_denies_path(tmp_path: Path):
    path = tmp_path / "README.md"
    path.write_text("hello", encoding="utf-8")
    uri = "repo:///README.md"
    cfg = RepoResourceConfig(allow_paths=("src/*",))
    with pytest.raises(ValueError):
        read_repo_resource(uri, repo_root=tmp_path, config=cfg)


def test_parse_snapshot_uri():
    snapshot = parse_snapshot_uri("repo://snapshot?prefix=src&pattern=*.py&limit=5&hash=true")
    assert snapshot.prefix == "src"
    assert snapshot.pattern == "*.py"
    assert snapshot.limit == 5
    assert snapshot.include_hash is True


def test_read_repo_snapshot_filters_and_truncates(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "src" / "util.py").write_text("print('util')", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    cfg = RepoResourceConfig(allow_paths=("src/**",), max_entries=1)
    snapshot = read_repo_snapshot("repo://snapshot?prefix=src", repo_root=tmp_path, config=cfg)
    assert snapshot.total_entries == 2
    assert snapshot.truncated is True
    assert len(snapshot.entries) == 1
    assert all(entry.path.startswith("src/") for entry in snapshot.entries)
