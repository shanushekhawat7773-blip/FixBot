"""Deterministic scripted mock provider for tests and offline verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fixbot.config import ProviderConfig
from fixbot.providers.base import LLMProvider
from fixbot.tokens import estimate_messages_tokens, estimate_tokens
from fixbot.types import ModelResponse

ResponderFn = Callable[[str, list[dict[str, Any]], int], ModelResponse]


class MockProvider(LLMProvider):
    """Replays pre-scripted responses or invokes a callable without network access."""

    def __init__(
        self,
        config: ProviderConfig | None = None,
        responses: list[ModelResponse] | None = None,
        responder: ResponderFn | None = None,
    ) -> None:
        super().__init__(
            config
            or ProviderConfig(name="mock", model="mock-deterministic-v1", trains_on_data=False)
        )
        self._responses = list(responses or [])
        self._responder = responder
        self.call_count = 0
        self.recorded_messages: list[list[dict[str, Any]]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> ModelResponse:
        idx = self.call_count
        self.call_count += 1
        self.recorded_messages.append([dict(m) for m in messages])

        if self._responder is not None:
            resp = self._responder(system_prompt, messages, idx)
        elif idx < len(self._responses):
            resp = self._responses[idx]
        else:
            resp = ModelResponse(
                content="Unable to produce a fix with the scripted mock provider.",
                model=self.model,
            )

        if resp.input_tokens == 0:
            resp.input_tokens = estimate_messages_tokens(messages)
        if resp.output_tokens == 0:
            resp.output_tokens = estimate_tokens(resp.content)
        if not resp.model:
            resp.model = self.model
        return resp
