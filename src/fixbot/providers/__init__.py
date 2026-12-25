"""Provider factory switching Gemini, Groq, OpenRouter, Ollama, and Mock cleanly."""

from __future__ import annotations

from fixbot.config import ProviderConfig
from fixbot.providers.base import LLMProvider
from fixbot.providers.gemini import GeminiProvider
from fixbot.providers.mock import MockProvider
from fixbot.providers.openai_compat import OpenAICompatProvider


def create_provider(config: ProviderConfig) -> LLMProvider:
    """Instantiate the configured provider adapter."""
    name = config.name.strip().lower()
    if name in {"groq", "openrouter", "ollama"}:
        return OpenAICompatProvider(config)
    if name == "gemini":
        return GeminiProvider(config)
    if name == "mock":
        return MockProvider(config)
    raise ValueError(
        f"Unsupported provider '{config.name}'. Supported: groq, gemini, openrouter, ollama, mock."
    )
