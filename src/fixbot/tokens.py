"""Zero-dependency token estimation and cost computation."""

from __future__ import annotations

import json
import math
from typing import Any


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively (~3.6 chars/token for code-heavy text).

    When a provider returns exact usage counts, FixBot uses those instead.
    This estimator is used for pre-flight budgeting and AST snippet packing.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.6))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total tokens across a chat message list."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        else:
            total += estimate_tokens(json.dumps(content, ensure_ascii=False))
    return total


def estimate_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m_usd: float,
    output_cost_per_1m_usd: float,
) -> float:
    """Calculate USD cost for a single call (0.0 for free tiers and local Ollama)."""
    return (
        (input_tokens / 1_000_000.0) * input_cost_per_1m_usd
        + (output_tokens / 1_000_000.0) * output_cost_per_1m_usd
    )


def truncate_to_tokens(text: str, max_tokens: int, *, notice: str = "\n... [truncated] ...") -> str:
    """Truncate text cleanly to fit within an approximate token ceiling."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    char_budget = max(0, int(max_tokens * 3.6) - len(notice))
    return text[:char_budget] + notice
