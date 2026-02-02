import click
import pytest
from typer.testing import CliRunner

from kglib.cli.main import app


def test_cli_parsers_lists_builtins():
    runner = CliRunner()
    result = runner.invoke(app, ["parsers"])
    assert result.exit_code == 0
    assert "markdown" in result.stdout
    assert "text" in result.stdout
    assert "model" in result.stdout


def test_cli_llm_pin_updates_config(tmp_path):
    config_path = tmp_path / "parser.json"
    config_path.write_text("{\"allow_llm\": true}")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "llm-pin",
            "--config",
            str(config_path),
            "--spec",
            "chunking_v1",
        ],
    )

    assert result.exit_code == 0
    updated = config_path.read_text()
    assert "structured_schema_hash" in updated


def test_cli_schema_check(tmp_path):
    graph_path = tmp_path / "graph.json"
    graph_path.write_text("{\"graph\":{\"nodes\":[],\"edges\":[]}}")
    runner = CliRunner()
    result = runner.invoke(app, ["schema-check", "--graph-json", str(graph_path)])

    assert result.exit_code == 0


def test_schema_budget_enforced():
    from kglib.cli.main import _enforce_schema_budgets

    snapshot = {"overall": {"llm_schema_mismatch": 2, "llm_schema_missing": 0, "llm_schema_unknown": 0}}
    with pytest.raises(click.exceptions.Exit):
        _enforce_schema_budgets(snapshot, mismatch_budget=1, missing_budget=None, unknown_budget=None)


def test_ingest_telemetry_brief_output(tmp_path):
    from kglib.cli.main import app

    test_file = tmp_path / "doc.txt"
    test_file.write_text("Alpha")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest",
            "--source",
            str(test_file),
            "--parser",
            "text",
            "--no-synthesize-entities",
            "--telemetry-brief",
        ],
    )

    assert result.exit_code == 0
    assert "llm_schema_mismatch" in result.stdout


def test_ingest_telemetry_health_output(tmp_path):
    test_file = tmp_path / "doc.txt"
    test_file.write_text("Alpha")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "ingest",
            "--source",
            str(test_file),
            "--parser",
            "text",
            "--no-synthesize-entities",
            "--telemetry-health",
        ],
    )

    assert result.exit_code == 0
    assert "schema_health" in result.stdout


def test_cli_telemetry_summary(tmp_path):
    log_path = tmp_path / "telemetry.jsonl"
    log_path.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":1}}\n"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "telemetry-summary",
            "--telemetry-log",
            str(log_path),
        ],
    )

    assert result.exit_code == 0
    assert "llm_schema_mismatch" in result.stdout


def test_cli_telemetry_summary_compact(tmp_path):
    log_path = tmp_path / "telemetry.jsonl"
    log_path.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":2}}\n"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "telemetry-summary",
            "--telemetry-log",
            str(log_path),
            "--compact",
        ],
    )

    assert result.exit_code == 0
    assert "snapshot" not in result.stdout


def test_cli_telemetry_summary_multiple_logs(tmp_path):
    log_a = tmp_path / "a.jsonl"
    log_b = tmp_path / "b.jsonl"
    log_a.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":1}}\n"
    )
    log_b.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":2}}\n"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "telemetry-summary",
            "--telemetry-logs",
            f"{log_a},{log_b}",
            "--compact",
        ],
    )

    assert result.exit_code == 0
    assert "llm_schema_mismatch" in result.stdout


def test_cli_telemetry_summary_glob(tmp_path):
    log_a = tmp_path / "a.jsonl"
    log_b = tmp_path / "b.jsonl"
    log_a.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":1}}\n"
    )
    log_b.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":1}}\n"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "telemetry-summary",
            "--telemetry-glob",
            str(tmp_path / "*.jsonl"),
            "--compact",
        ],
    )

    assert result.exit_code == 0
    assert "llm_schema_mismatch" in result.stdout


def test_cli_telemetry_summary_badge(tmp_path):
    log_path = tmp_path / "telemetry.jsonl"
    log_path.write_text(
        "{\"event\":\"parse_complete\",\"details\":{\"parser\":\"ModelParser\",\"status\":\"ok\",\"duration_ms\":1.0,"
        "\"chunk_count\":1,\"truncated\":false,\"llm_schema_mismatch\":1}}\n"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "telemetry-summary",
            "--telemetry-log",
            str(log_path),
            "--badge",
        ],
    )

    assert result.exit_code == 0
    assert "schema_health" in result.stdout


def test_extract_llm_schema_counts_from_details():
    from kglib.cli.main import _extract_llm_schema_counts

    class _Result:
        details = {
            "llm_schema_hash_mismatch_ids": ["A", "B"],
            "missing_llm_schema_hash_ids": ["C"],
            "unknown_llm_schema_ids": [],
        }
        issues = []

    mismatch, missing, unknown = _extract_llm_schema_counts(_Result())
    assert (mismatch, missing, unknown) == (2, 1, 0)


def test_extract_llm_schema_counts_from_issues():
    from kglib.cli.main import _extract_llm_schema_counts
    from kglib.graph.lint import GraphLintIssue

    class _Result:
        details = {}
        issues = [
            GraphLintIssue(code="llm_schema_hash_mismatch", message="x", details={"count": 3}),
            GraphLintIssue(code="missing_llm_schema_hash", message="y", details={"count": 1}),
            GraphLintIssue(code="unknown_llm_schema", message="z", details={"count": 2}),
        ]

    mismatch, missing, unknown = _extract_llm_schema_counts(_Result())
    assert (mismatch, missing, unknown) == (3, 1, 2)


def test_telemetry_config_merge(tmp_path):
    from kglib.cli.main import _load_telemetry_config, _merge_telemetry_config

    cfg_path = tmp_path / "telemetry.json"
    cfg_path.write_text(
        "{\"telemetry_log\":\"/tmp/telemetry.jsonl\",\"telemetry_brief\":true,\"schema_mismatch_budget\":2}"
    )
    cfg = _load_telemetry_config(cfg_path)
    merged = _merge_telemetry_config(
        cfg,
        telemetry_log=None,
        telemetry_summary=False,
        telemetry_brief=False,
        telemetry_health=False,
        mismatch_budget=None,
        missing_budget=None,
        unknown_budget=None,
    )

    assert str(merged[0]) == "/tmp/telemetry.jsonl"
    assert merged[2] is True
    assert merged[4] == 2


def test_quality_telemetry_config_merge(tmp_path):
    from kglib.cli.main import _load_telemetry_config, _merge_telemetry_config

    cfg_path = tmp_path / "telemetry.json"
    cfg_path.write_text(
        "{\"schema_mismatch_budget\":1,\"schema_missing_budget\":2,\"schema_unknown_budget\":3}"
    )
    cfg = _load_telemetry_config(cfg_path)
    merged = _merge_telemetry_config(
        cfg,
        telemetry_log=None,
        telemetry_summary=False,
        telemetry_brief=False,
        telemetry_health=False,
        mismatch_budget=None,
        missing_budget=None,
        unknown_budget=None,
    )

    assert merged[4] == 1
    assert merged[5] == 2
    assert merged[6] == 3


def test_telemetry_env_override(monkeypatch, tmp_path):
    from kglib.cli.main import _telemetry_env

    cfg_path = tmp_path / "telemetry.json"
    cfg_path.write_text("{}")
    monkeypatch.setenv("KGLIB_TELEMETRY_CONFIG", str(cfg_path))
    assert _telemetry_env() == cfg_path
