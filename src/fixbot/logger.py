"""Structured JSONL event logger that scrubs secrets before touching disk."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fixbot.privacy import redact_secrets


def _scrub_obj(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        return {str(k): _scrub_obj(v, extra_secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_obj(v, extra_secrets) for v in value]
    if isinstance(value, tuple):
        return [_scrub_obj(v, extra_secrets) for v in value]
    return value


class EventLogger:
    """Append-only JSONL audit log for every model call, tool call, and guard event."""

    def __init__(self, log_path: str | Path, *, extra_secrets: tuple[str, ...] = ()) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._extra_secrets = extra_secrets

    def log(self, event_type: str, **payload: Any) -> None:
        record = {
            "ts": round(time.time(), 4),
            "event": event_type,
            "data": _scrub_obj(payload, self._extra_secrets),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_events(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events
