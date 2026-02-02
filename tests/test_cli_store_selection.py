from typer.testing import CliRunner

from kglib.cli.main import app


def test_ingest_repo_memgraph_requires_uri(tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["ingest-repo", "--repo", str(tmp_path), "--store", "memgraph"],
    )
    assert result.exit_code != 0
    assert "Bolt URI required" in result.stdout


def test_ingest_repo_memgraph_uses_store(tmp_path, monkeypatch):
    calls = []

    class DummyMemgraphStore:
        def __init__(self, uri, user="", password=""):  # type: ignore[no-untyped-def]
            calls.append((uri, user, password))

    class DummyIngestor:
        def __init__(self, repo_root, graph_store=None, config=None):  # type: ignore[no-untyped-def]
            self.graph_store = graph_store

        def ingest(self):  # type: ignore[no-untyped-def]
            from kglib.ingest.repo_ingest import RepoIngestStats

            return RepoIngestStats(python_files=0, markdown_files=0, nodes=0, edges=0)

    monkeypatch.setattr("kglib.store.memgraph_store.MemgraphGraphStore", DummyMemgraphStore)
    monkeypatch.setattr("kglib.ingest.repo_ingest.RepoIngestor", DummyIngestor)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest-repo",
            "--repo",
            str(tmp_path),
            "--store",
            "memgraph",
            "--neo4j-uri",
            "bolt://localhost:7687",
        ],
    )
    assert result.exit_code == 0
    assert calls == [("bolt://localhost:7687", "", "")]


def test_ingest_memgraph_requires_uri(tmp_path, monkeypatch):
    class DummyExtractor:
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            pass

        def extract(self, chunks):  # type: ignore[no-untyped-def]
            from kglib.core.models import ExtractionResult

            return ExtractionResult(entities=[], relations=[])

    monkeypatch.setattr("kglib.ingest.extractors.spacy_ner.SpacyNERExtractor", DummyExtractor)

    file_path = tmp_path / "note.txt"
    file_path.write_text("hello")
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["ingest", "--source", str(file_path), "--store", "memgraph"],
    )
    assert result.exit_code != 0
    assert "Bolt URI required" in result.stdout


def test_ingest_memgraph_uses_store(tmp_path, monkeypatch):
    calls = []

    class DummyExtractor:
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            pass

        def extract(self, chunks):  # type: ignore[no-untyped-def]
            from kglib.core.models import ExtractionResult

            return ExtractionResult(entities=[], relations=[])

    class DummyMemgraphStore:
        def __init__(self, uri, user="", password=""):  # type: ignore[no-untyped-def]
            calls.append((uri, user, password))

        def upsert_nodes(self, nodes):  # type: ignore[no-untyped-def]
            pass

        def upsert_edges(self, edges):  # type: ignore[no-untyped-def]
            pass

    monkeypatch.setattr("kglib.ingest.extractors.spacy_ner.SpacyNERExtractor", DummyExtractor)
    monkeypatch.setattr("kglib.store.memgraph_store.MemgraphGraphStore", DummyMemgraphStore)

    file_path = tmp_path / "note.txt"
    file_path.write_text("hello")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest",
            "--source",
            str(file_path),
            "--store",
            "memgraph",
            "--neo4j-uri",
            "bolt://localhost:7687",
        ],
    )
    assert result.exit_code == 0
    assert calls == [("bolt://localhost:7687", "", "")]


def test_query_neo4j_requires_credentials():
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "query",
            "--store",
            "neo4j",
            "--neo4j-uri",
            "bolt://localhost:7687",
            "--cypher",
            "MATCH (n) RETURN n LIMIT 1",
        ],
    )
    assert result.exit_code != 0
    assert "Neo4j credentials required" in result.stdout


def test_query_memgraph_uses_store(monkeypatch):
    calls = []

    class DummyMemgraphStore:
        def __init__(self, uri, user="", password=""):  # type: ignore[no-untyped-def]
            calls.append((uri, user, password))

        def query(self, query, params=None):  # type: ignore[no-untyped-def]
            return [{"ok": True}]

    monkeypatch.setattr("kglib.store.memgraph_store.MemgraphGraphStore", DummyMemgraphStore)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "query",
            "--store",
            "memgraph",
            "--neo4j-uri",
            "bolt://localhost:7687",
            "--cypher",
            "MATCH (n) RETURN n LIMIT 1",
        ],
    )
    assert result.exit_code == 0
    assert calls == [("bolt://localhost:7687", "", "")]
