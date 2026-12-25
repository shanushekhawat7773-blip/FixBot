"""Deterministic SQLite response cache to preserve free-tier daily quotas."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from fixbot.types import ModelResponse, ToolCall


def make_cache_key(
    *,
    provider: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
) -> str:
    """Compute a stable SHA-256 cache key for a model request."""
    payload = {
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "system_prompt": system_prompt,
        "messages": messages,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ResponseCache:
    """Simple, thread-safe-enough SQLite cache for LLM responses."""

    def __init__(self, db_path: str | Path, *, enabled: bool = True) -> None:
        self.db_path = Path(db_path)
        self.enabled = enabled
        self._conn: sqlite3.Connection | None = None
        if self.enabled:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    raw_stop_reason TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def get(self, key: str) -> ModelResponse | None:
        if not self.enabled or self._conn is None:
            return None
        row = self._conn.execute(
            """
            SELECT model, content, tool_calls_json, input_tokens, output_tokens, raw_stop_reason
            FROM response_cache
            WHERE cache_key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            return None
        model, content, tc_json, in_tok, out_tok, stop_reason = row
        tool_calls = [ToolCall(**item) for item in json.loads(tc_json)]
        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cached=True,
            model=str(model),
            raw_stop_reason=str(stop_reason),
        )

    def set(self, key: str, provider: str, response: ModelResponse) -> None:
        if not self.enabled or self._conn is None:
            return
        tc_json = json.dumps([tc.to_dict() for tc in response.tool_calls], ensure_ascii=False)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO response_cache
            (cache_key, provider, model, content, tool_calls_json,
             input_tokens, output_tokens, raw_stop_reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                provider,
                response.model,
                response.content,
                tc_json,
                response.input_tokens,
                response.output_tokens,
                response.raw_stop_reason,
                time.time(),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
