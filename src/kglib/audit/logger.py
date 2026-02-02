from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditEvent:
    timestamp: str
    action: str
    status: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "action": self.action,
            "status": self.status,
            "details": self.details,
        }


class AuditLogger:
    def __init__(self, path: Path, enabled: bool = True, max_payload_chars: int = 4000) -> None:
        self._path = Path(path)
        self._enabled = enabled
        self._max_payload_chars = max_payload_chars

    def log(self, action: str, status: str, details: dict[str, Any] | None = None) -> None:
        if not self._enabled:
            return
        payload = details or {}
        event = AuditEvent(
            timestamp=_now_iso(),
            action=action,
            status=status,
            details=_truncate_payload(payload, self._max_payload_chars),
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")


class NullAuditLogger(AuditLogger):
    def __init__(self) -> None:
        super().__init__(Path("/dev/null"), enabled=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_payload(payload: dict[str, Any], max_chars: int) -> dict[str, Any]:
    if max_chars <= 0:
        return {}
    try:
        text = json.dumps(payload, ensure_ascii=False)
    except Exception:
        return {"payload": "<unserializable>"}
    if len(text) <= max_chars:
        return payload
    truncated = text[:max_chars]
    return {"payload": truncated, "truncated": True}
