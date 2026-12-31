"""Tests for SQLite response cache, token estimation, and secret-scrubbing logger."""

from __future__ import annotations

from pathlib import Path

from fixbot.cache import ResponseCache, make_cache_key
from fixbot.logger import EventLogger
from fixbot.tokens import estimate_cost_usd, estimate_tokens, truncate_to_tokens
from fixbot.types import ModelResponse, ToolCall


def test_cache_round_trip(tmp_path: Path) -> None:
    db = tmp_path / "cache.sqlite"
    key = make_cache_key(
        provider="groq",
        model="llama-3.3-70b-versatile",
        system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
    )
    with ResponseCache(db) as cache:
        assert cache.get(key) is None
        resp = ModelResponse(
            content="fixed it",
            tool_calls=[ToolCall(name="edit_file", arguments={"path": "a.py"}, call_id="1")],
            input_tokens=100,
            output_tokens=20,
            model="llama-3.3-70b-versatile",
        )
        cache.set(key, "groq", resp)
        hit = cache.get(key)
        assert hit is not None
        assert hit.cached is True
        assert hit.content == "fixed it"
        assert hit.tool_calls[0].name == "edit_file"
        assert hit.total_tokens == 120


def test_tokens_and_cost() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("def foo(): return 1") > 0
    assert (
        estimate_cost_usd(
            input_tokens=1_000_000,
            output_tokens=500_000,
            input_cost_per_1m_usd=0.0,
            output_cost_per_1m_usd=0.0,
        )
        == 0.0
    )
    short = truncate_to_tokens("x" * 2000, 50)
    assert "[truncated]" in short


def test_logger_redacts_secrets(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    logger = EventLogger(log_file, extra_secrets=("topsecret12345",))
    logger.log("model_call", note="leak topsecret12345 and gsk_abcdefghijklmnopqrstuv")
    events = logger.read_events()
    assert len(events) == 1
    serialized = str(events[0])
    assert "topsecret12345" not in serialized
    assert "gsk_abcdefghijklmnopqrstuv" not in serialized
