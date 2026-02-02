from typer.testing import CliRunner

from kglib.cli.main import app


def test_ingest_repo_passes_doc_parser_config(tmp_path, monkeypatch):
    captured = {}

    class DummyIngestor:
        def __init__(self, repo_root, graph_store=None, config=None):  # type: ignore[no-untyped-def]
            captured["config"] = config

        def ingest(self):  # type: ignore[no-untyped-def]
            from kglib.ingest.repo_ingest import RepoIngestStats

            return RepoIngestStats()

    monkeypatch.setattr("kglib.ingest.repo_ingest.RepoIngestor", DummyIngestor)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest-repo",
            "--repo",
            str(tmp_path),
            "--doc-parser",
            "text",
            "--doc-ext",
            ".txt",
            "--doc-parser-config",
            "{\"max_chunks\": 5}",
            "--include-doc-chunks",
        ],
    )
    assert result.exit_code == 0
    cfg = captured["config"]
    assert cfg.doc_parser == "text"
    assert cfg.doc_extensions == (".txt",)
    assert cfg.doc_parser_config == {"max_chunks": 5}
    assert cfg.include_doc_chunks is True
