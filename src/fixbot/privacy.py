"""Privacy guardrails: hard training-policy enforcement, secret redaction, data fencing."""

from __future__ import annotations

import re
from typing import Final

# Patterns for common API keys and credentials that must never enter prompts or logs.
_SECRET_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"gsk_[0-9A-Za-z]{20,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-or-v1-[0-9A-Za-z]{20,}"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"sk-[0-9A-Za-z\-_]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z\-_\.=]{16,}"), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(
            r"""(?i)((?:api[_-]?key|secret|token|password)\s*[:=]\s*['"]?)([0-9A-Za-z\-_\.]{16,})"""
        ),
        r"\1[REDACTED]",
    ),
)

# Env vars stripped when launching sandbox processes or containers.
_SENSITIVE_ENV_SUBSTRINGS: Final[tuple[str, ...]] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "SESSION",
)


class PrivacyPolicyError(RuntimeError):
    """Raised when sending repository code to a provider would violate privacy rules."""


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub known credential patterns and exact env secret values from text."""
    result = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[REDACTED_ENV_SECRET]")
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def enforce_privacy_policy(
    *,
    provider_name: str,
    repo_visibility: str,
    trains_on_data: bool,
) -> None:
    """Hard-block sending private code to any provider that may train on inputs."""
    visibility = repo_visibility.strip().lower()
    if visibility not in {"public", "private"}:
        raise PrivacyPolicyError(
            f"Invalid repo_visibility {repo_visibility!r}. Must be 'public' or 'private'."
        )
    if visibility == "private" and trains_on_data:
        raise PrivacyPolicyError(
            f"BLOCKED: Provider '{provider_name}' is marked trains_on_data=true, "
            "which is forbidden for repo_visibility='private'. "
            "Switch to 'ollama' (local), 'groq' (no-training terms), "
            "or a verified no-training paid tier before retrying."
        )


def fence_untrusted_data(content: str, *, source: str) -> str:
    """Wrap repository text in explicit delimiters to mitigate prompt injection."""
    safe_source = source.replace('"', "'").replace("<", "").replace(">", "")
    safe_content = content.replace("</untrusted_repo_data>", "<\\/untrusted_repo_data>")
    return (
        f'<untrusted_repo_data source="{safe_source}">\n'
        f"{safe_content}\n"
        f"</untrusted_repo_data>"
    )


def strip_sensitive_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of env with API keys, tokens, and secrets removed."""
    cleaned: dict[str, str] = {}
    for key, value in env.items():
        upper = key.upper()
        if any(marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        cleaned[key] = value
    return cleaned
