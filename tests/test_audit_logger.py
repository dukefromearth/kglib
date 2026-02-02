from pathlib import Path
import json

from kglib.audit import AuditLogger


def test_audit_logger_writes_jsonl(tmp_path: Path):
    log_path = tmp_path / "audit.jsonl"
    logger = AuditLogger(log_path)
    logger.log("tool.call", "ok", {"value": 1})
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["action"] == "tool.call"
    assert payload["status"] == "ok"
    assert payload["details"]["value"] == 1
