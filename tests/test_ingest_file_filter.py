from pathlib import Path

from kglib.ingest.file_filter import iter_ingest_files, normalize_extensions, parse_extension_list


def test_parse_extension_list_normalizes():
    assert parse_extension_list(".md,txt") == (".md", ".txt")
    assert normalize_extensions(["MD", ".txt"]) == (".md", ".txt")


def test_iter_ingest_files_filters(tmp_path: Path):
    (tmp_path / "keep.txt").write_text("ok")
    (tmp_path / "skip.md").write_text("no")
    (tmp_path / ".hidden.txt").write_text("hidden")

    files = list(
        iter_ingest_files(
            tmp_path,
            include_exts=(".txt",),
            exclude_exts=None,
            include_hidden=False,
        )
    )
    assert [f.name for f in files] == ["keep.txt"]


def test_iter_ingest_files_max_bytes(tmp_path: Path):
    small = tmp_path / "small.txt"
    large = tmp_path / "large.txt"
    small.write_text("ok")
    large.write_text("x" * 10)

    files = list(iter_ingest_files(tmp_path, max_file_bytes=5))
    names = {f.name for f in files}
    assert "small.txt" in names
    assert "large.txt" not in names
