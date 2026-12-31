"""Shared OpenAI-compatible REST adapter for Groq, OpenRouter, and local Ollama."""

from __future__ import annotations

import json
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


class OpenAICompatProvider(LLMProvider):
    """Calls /chat/completions for Groq, OpenRouter (:free), and Ollama."""

    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        super().__init__(config)
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self.config.get_api_key()
        if self.config.api_key_env and not api_key:
            raise ProviderError(
                f"Missing API key in environment variable '{self.config.api_key_env}' "
                f"for provider '{self.config.name}'."
            )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.config.name == "openrouter":
            headers["X-Title"] = "FixBot"
        return headers

    def generate(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> ModelResponse:
        if not self.config.base_url:
            raise ProviderError(f"base_url is not configured for provider '{self.config.name}'.")

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        full_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        full_messages.extend(messages)

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": full_messages,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in tools
            ]
            body["tool_choice"] = "auto"

        headers = self._headers()
        is_loopback = any(h in url for h in ("://127.0.0.1", "://localhost", "://[::1]"))
        client = self._client or httpx.Client(
            timeout=self.config.request_timeout_seconds,
            trust_env=(not is_loopback),
        )
        should_close = self._client is None
        try:
            try:
                resp = request_with_backoff(
                    lambda: client.post(url, headers=headers, json=body),
                    max_retries=self.config.max_retries,
                )
            except ProviderError as exc:
                # Some free models reject native `tools`; retry once cleanly without `tools`
                # and rely on the JSON-action prompt contract instead.
                err_low = str(exc).lower()
                if tools and "400" in err_low and ("tool" in err_low or "function" in err_low):
                    body.pop("tools", None)
                    body.pop("tool_choice", None)
                    resp = request_with_backoff(
                        lambda: client.post(url, headers=headers, json=body),
                        max_retries=self.config.max_retries,
                    )
                else:
                    raise
        finally:
            if should_close:
                client.close()

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"Empty choices returned by {self.config.name}: {str(data)[:300]}")

        choice = choices[0]
        message = choice.get("message") or {}
        raw_content = message.get("content") or ""
        content = strip_thinking_tags(str(raw_content))
        raw_calls = message.get("tool_calls") or []
        tool_calls: list[ToolCall] = []

        for idx, tc in enumerate(raw_calls, start=1):
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            parsed_args: dict[str, Any]
            if isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args) if raw_args.strip() else {}
                    parsed_args = (
                        loaded
                        if isinstance(loaded, dict)
                        else {"_raw_json_error": "expected object"}
                    )
                except json.JSONDecodeError as exc:
                    parsed_args = {"_raw_json_error": str(exc)}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {"_raw_json_error": "unsupported argument payload"}
            if fn_name:
                tool_calls.append(
                    ToolCall(
                        name=fn_name, arguments=parsed_args, call_id=str(tc.get("id", f"tc-{idx}"))
                    )
                )

        if not tool_calls and content and tools:
            parsed = parse_json_action(content)
            if parsed is not None:
                fallback_text, fallback_calls = parsed
                if fallback_calls:
                    tool_calls = fallback_calls
                elif fallback_text:
                    content = fallback_text

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or estimate_messages_tokens(full_messages))
        out_tok = int(usage.get("completion_tokens") or estimate_tokens(content))

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached=False,
            model=str(data.get("model") or self.config.model),
            raw_stop_reason=str(choice.get("finish_reason") or ""),
        )
