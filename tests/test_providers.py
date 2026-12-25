"""Tests for LLM providers: Retry-After backoff, OpenAI-compat, Gemini, JSON fallback."""

from __future__ import annotations

import httpx
import pytest

from fixbot.config import ProviderConfig
from fixbot.providers.base import RateLimitError, parse_json_action, request_with_backoff
from fixbot.providers.gemini import GeminiProvider
from fixbot.providers.openai_compat import OpenAICompatProvider
from fixbot.tools import TOOL_SCHEMAS


def test_parse_json_action_variants() -> None:
    parsed = parse_json_action('```json\n{"tool": "read_file", "arguments": {"path": "a.py"}}\n```')
    assert parsed is not None
    _, calls = parsed
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.py"}

    done = parse_json_action('{"done": true, "explanation": "All good."}')
    assert done == ("All good.", [])


def test_request_with_backoff_retries_429_and_respects_retry_after() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler() -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="slow down")
        return httpx.Response(200, json={"ok": True})

    resp = request_with_backoff(handler, max_retries=2, sleep_fn=sleeps.append)
    assert resp.status_code == 200
    assert calls["n"] == 2
    assert sleeps and sleeps[0] >= 2.0


def test_request_with_backoff_raises_rate_limit_when_exhausted() -> None:
    with pytest.raises(RateLimitError):
        request_with_backoff(
            lambda: httpx.Response(429, text="quota"),
            max_retries=1,
            sleep_fn=lambda _: None,
        )


def test_openai_compat_provider_tool_call_and_usage(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_testkeyvalue1234567890")

    def fake_transport(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer gsk_testkeyvalue1234567890"
        return httpx.Response(
            200,
            json={
                "model": "llama-3.3-70b-versatile",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": '{"path":"a.py","old_text":"-","new_text":"+"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
        )

    cfg = ProviderConfig(
        name="groq",
        model="llama-3.3-70b-versatile",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        trains_on_data=False,
    )
    with httpx.Client(transport=httpx.MockTransport(fake_transport)) as client:
        provider = OpenAICompatProvider(cfg, client=client)
        resp = provider.generate(
            system_prompt="sys",
            messages=[{"role": "user", "content": "fix"}],
            tools=TOOL_SCHEMAS,
        )
    assert resp.tool_calls[0].name == "edit_file"
    assert resp.input_tokens == 120
    assert resp.output_tokens == 30


def test_gemini_provider_function_call(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey12345678901234567890123456")

    def fake_transport(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"].startswith("AIzaTestKey")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "run_tests",
                                        "args": {"scope": "full"},
                                    }
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 15},
            },
        )

    cfg = ProviderConfig(
        name="gemini",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
        trains_on_data=True,
    )
    with httpx.Client(transport=httpx.MockTransport(fake_transport)) as client:
        provider = GeminiProvider(cfg, client=client)
        resp = provider.generate(
            system_prompt="sys",
            messages=[{"role": "user", "content": "check"}],
            tools=TOOL_SCHEMAS,
        )
    assert resp.tool_calls[0].name == "run_tests"
    assert resp.tool_calls[0].arguments == {"scope": "full"}
    assert resp.total_tokens == 105
