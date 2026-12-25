"""Base LLM provider contract with polite retry/backoff and reasoning-tag cleanup."""

from __future__ import annotations

import json
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx

from fixbot.config import ProviderConfig
from fixbot.types import ModelResponse, ToolCall

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m)?\s*$", flags=re.IGNORECASE)


class ProviderError(RuntimeError):
    """Raised on non-retryable provider failures (auth, bad request, network)."""


class RateLimitError(ProviderError):
    """Raised when rate limits persist after all polite backoff retries."""


def strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by open-weight reasoning models."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def parse_retry_after_seconds(headers: httpx.Headers) -> float | None:
    """Parse Retry-After or Groq x-ratelimit-reset-* duration headers cleanly."""
    for header_name in ("Retry-After", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        raw = headers.get(header_name)
        if not raw:
            continue
        match = _DURATION_RE.match(raw)
        if not match:
            continue
        val = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            return val / 1000.0
        if unit == "m":
            return val * 60.0
        return val
    return None


def parse_json_action(text: str) -> tuple[str, list[ToolCall]] | None:
    """Parse a JSON action block emitted by models without native tool-calling."""
    cleaned = strip_thinking_tags(text)
    candidates: list[str] = []
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates.extend(fenced)
    stripped = cleaned.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    else:
        brace_start = stripped.find("{")
        brace_end = stripped.rfind("}")
        if 0 <= brace_start < brace_end:
            candidates.append(stripped[brace_start : brace_end + 1])

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("done") is True:
            return str(obj.get("explanation", cleaned)), []
        tool_name = obj.get("tool") or obj.get("action")
        args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
        if isinstance(tool_name, str) and isinstance(args, dict):
            return "", [ToolCall(name=tool_name, arguments=args, call_id="json-1")]
    return None


class LLMProvider(ABC):
    """Swappable LLM adapter interface."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def model(self) -> str:
        return self.config.model

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> ModelResponse:
        """Send a normalized chat request and return a ModelResponse."""


def request_with_backoff(
    fn: Callable[[], httpx.Response],
    *,
    max_retries: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Execute an HTTP call with polite Retry-After + exponential backoff on 429/5xx."""
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            resp = fn()
        except httpx.TimeoutException as exc:
            last_error = f"Request timed out: {exc}"
            if attempt >= max_retries:
                raise ProviderError(last_error) from exc
            delay = min(max_delay, base_delay * (2**attempt) + random.uniform(0.0, 0.5))
            sleep_fn(delay)
            continue
        except httpx.HTTPError as exc:
            last_error = f"HTTP transport error: {exc}"
            if attempt >= max_retries:
                raise ProviderError(last_error) from exc
            delay = min(max_delay, base_delay * (2**attempt) + random.uniform(0.0, 0.5))
            sleep_fn(delay)
            continue

        if resp.status_code == 429:
            last_error = f"HTTP 429 rate limited: {resp.text[:240]}"
            if attempt >= max_retries:
                raise RateLimitError(last_error)
            retry_after = parse_retry_after_seconds(resp.headers)
            delay = base_delay * (2**attempt) + random.uniform(0.1, 0.6)
            if retry_after is not None:
                delay = max(delay, retry_after)
            sleep_fn(min(max_delay, delay))
            continue

        if resp.status_code in {500, 502, 503, 504}:
            last_error = f"HTTP {resp.status_code}: {resp.text[:240]}"
            if attempt >= max_retries:
                raise ProviderError(last_error)
            delay = min(max_delay, base_delay * (2**attempt) + random.uniform(0.0, 0.5))
            sleep_fn(delay)
            continue

        if resp.status_code >= 400:
            raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:400]}")

        return resp

    raise ProviderError(last_error or "Unknown request failure.")
