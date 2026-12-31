"""Direct REST adapter for Google Gemini API (generateContent)."""

from __future__ import annotations

from typing import Any

import httpx

from fixbot.config import ProviderConfig
from fixbot.providers.base import (
    LLMProvider,
    ProviderError,
    parse_json_action,
    request_with_backoff,
    strip_thinking_tags,
)
from fixbot.tokens import estimate_messages_tokens, estimate_tokens
from fixbot.types import ModelResponse, ToolCall


def _merge_consecutive_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert chat messages to Gemini contents, merging consecutive same-role turns."""
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content", ""))
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    return contents


class GeminiProvider(LLMProvider):
    """Calls Gemini generateContent REST API using GEMINI_API_KEY env var."""

    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        super().__init__(config)
        self._client = client

    def generate(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> ModelResponse:
        api_key = self.config.get_api_key()
        if not api_key:
            raise ProviderError(
                f"Missing API key in environment variable '{self.config.api_key_env}' "
                "for provider 'gemini'."
            )

        base = self.config.base_url.rstrip("/")
        url = f"{base}/models/{self.config.model}:generateContent"

        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": _merge_consecutive_contents(messages),
            "generationConfig": {"temperature": temperature},
        }
        if tools:
            body["tools"] = [
                {
                    "function_declarations": [
                        {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["parameters"],
                        }
                        for t in tools
                    ]
                }
            ]

        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        client = self._client or httpx.Client(timeout=self.config.request_timeout_seconds)
        should_close = self._client is None
        try:
            resp = request_with_backoff(
                lambda: client.post(url, headers=headers, json=body),
                max_retries=self.config.max_retries,
            )
        finally:
            if should_close:
                client.close()

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Gemini returned no candidates: {str(data)[:300]}")

        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, part in enumerate(parts, start=1):
            # Skip internal Gemini reasoning parts marked thought=true
            if part.get("thought") is True:
                continue
            if "text" in part and part["text"]:
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                fn_name = str(fc.get("name", ""))
                fn_args = fc.get("args") or {}
                if fn_name and isinstance(fn_args, dict):
                    tool_calls.append(
                        ToolCall(name=fn_name, arguments=fn_args, call_id=f"gem-{idx}")
                    )

        content = strip_thinking_tags("\n".join(text_parts))
        if not tool_calls and content and tools:
            parsed = parse_json_action(content)
            if parsed is not None:
                fallback_text, fallback_calls = parsed
                if fallback_calls:
                    tool_calls = fallback_calls
                elif fallback_text:
                    content = fallback_text

        meta = data.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount") or estimate_messages_tokens(messages))
        out_tok = int(meta.get("candidatesTokenCount") or estimate_tokens(content))

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached=False,
            model=self.config.model,
            raw_stop_reason=str(cand.get("finishReason") or ""),
        )
