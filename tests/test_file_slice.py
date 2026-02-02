from pathlib import Path

import pytest

from kglib.resources.file_slice import FileSliceRequest, parse_line_span, read_file_slice


def test_read_file_slice_basic(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    req = FileSliceRequest(repo_root=tmp_path, rel_path="sample.txt", start_line=2, end_line=3)
    result = read_file_slice(req)
    assert result.text == "two\nthree"
    assert result.start_line == 2
    assert result.end_line == 3
    assert result.line_count == 2


def test_read_file_slice_path_traversal(tmp_path: Path):
    outside = tmp_path / ".." / "escape.txt"
    with pytest.raises(ValueError):
        read_file_slice(FileSliceRequest(repo_root=tmp_path, rel_path=str(outside)))


def test_read_file_slice_extension_allowlist(tmp_path: Path):
    path = tmp_path / "sample.md"
    path.write_text("hello", encoding="utf-8")
    req = FileSliceRequest(
        repo_root=tmp_path,
        rel_path="sample.md",
        start_line=1,
        end_line=1,
        allow_extensions=(".py",),
    )
    with pytest.raises(ValueError):
        read_file_slice(req)


def test_parse_line_span():
    assert parse_line_span("10-20") == (10, 20)
    assert parse_line_span("5") == (5, 5)
    assert parse_line_span("") == (None, None)
