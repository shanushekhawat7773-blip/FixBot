"""Single-file TOML configuration loader for FixBot."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fixbot.privacy import enforce_privacy_policy


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a single LLM provider."""

    name: str
    model: str
    base_url: str = ""
    api_key_env: str = ""
    trains_on_data: bool = True
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    max_retries: int = 3
    request_timeout_seconds: float = 60.0

    def get_api_key(self) -> str:
        """Read API key strictly from environment variable (never stored in config)."""
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "").strip()


@dataclass(frozen=True)
class DockerConfig:
    """Resource caps for the Docker execution sandbox."""

    image: str = "fixbot-sandbox:latest"
    cpus: str = "1.0"
    memory: str = "512m"
    pids_limit: int = 128
    timeout_seconds: int = 60


@dataclass(frozen=True)
class FixBotConfig:
    """Top-level FixBot configuration loaded from TOML."""

    provider: str = "groq"
    repo_visibility: str = "public"
    sandbox: str = "docker"
    max_steps: int = 8
    max_total_tokens: int = 24000
    max_cost_usd: float = 0.0
    max_wall_seconds: int = 300
    max_diff_lines: int = 120
    localize_top_k: int = 6
    localize_max_tokens: int = 2500
    cache_enabled: bool = True
    cache_path: str = ".fixbot_cache.sqlite"
    runs_dir: str = ".fixbot_runs"
    docker: DockerConfig = field(default_factory=DockerConfig)
    providers: dict[str, ProviderConfig] = field(default_factory=dict)

    def active_provider_config(self, override: str | None = None) -> ProviderConfig:
        name = (override or self.provider).strip().lower()
        if name not in self.providers:
            available = ", ".join(sorted(self.providers))
            raise ValueError(f"Unknown provider '{name}'. Available: {available}")
        return self.providers[name]

    def validate_privacy(self, provider_override: str | None = None) -> ProviderConfig:
        pcfg = self.active_provider_config(provider_override)
        enforce_privacy_policy(
            provider_name=pcfg.name,
            repo_visibility=self.repo_visibility,
            trains_on_data=pcfg.trains_on_data,
        )
        return pcfg


def default_providers() -> dict[str, ProviderConfig]:
    """Safe, ₹0-first default definitions for supported providers."""
    return {
        "groq": ProviderConfig(
            name="groq",
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            trains_on_data=False,
            max_retries=4,
        ),
        "gemini": ProviderConfig(
            name="gemini",
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            api_key_env="GEMINI_API_KEY",
            trains_on_data=True,  # Free tier outside EEA/UK/CH may train on data
            max_retries=4,
        ),
        "openrouter": ProviderConfig(
            name="openrouter",
            model="qwen/qwen3-coder:free",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            trains_on_data=True,  # Upstream free providers vary; assume training risk
            max_retries=3,
        ),
        "ollama": ProviderConfig(
            name="ollama",
            model="gemma4:latest",
            base_url="http://127.0.0.1:11434/v1",
            api_key_env="",
            trains_on_data=False,
            max_retries=2,
            request_timeout_seconds=180.0,
        ),
        "mock": ProviderConfig(
            name="mock",
            model="mock-deterministic-v1",
            base_url="",
            api_key_env="",
            trains_on_data=False,
            max_retries=1,
        ),
    }


def load_config(path: str | Path | None = None) -> FixBotConfig:
    """Load FixBotConfig from TOML if present, otherwise return safe defaults."""
    providers = default_providers()
    if path is None:
        candidate = Path("fixbot.toml")
        if not candidate.exists():
            return FixBotConfig(providers=providers)
        path = candidate

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    fb: dict[str, Any] = raw.get("fixbot", {})
    sandbox_section: dict[str, Any] = raw.get("sandbox", {})
    docker_raw: dict[str, Any] = sandbox_section.get("docker", {})

    providers_raw: dict[str, Any] = raw.get("providers", {})
    for name, values in providers_raw.items():
        if not isinstance(values, dict):
            continue
        key = name.strip().lower()
        base = providers.get(key, ProviderConfig(name=key, model=""))
        providers[key] = ProviderConfig(
            name=key,
            model=str(values.get("model", base.model)),
            base_url=str(values.get("base_url", base.base_url)),
            api_key_env=str(values.get("api_key_env", base.api_key_env)),
            trains_on_data=bool(values.get("trains_on_data", base.trains_on_data)),
            input_cost_per_1m_usd=float(
                values.get("input_cost_per_1m_usd", base.input_cost_per_1m_usd)
            ),
            output_cost_per_1m_usd=float(
                values.get("output_cost_per_1m_usd", base.output_cost_per_1m_usd)
            ),
            max_retries=int(values.get("max_retries", base.max_retries)),
            request_timeout_seconds=float(
                values.get("request_timeout_seconds", base.request_timeout_seconds)
            ),
        )

    docker_cfg = DockerConfig(
        image=str(docker_raw.get("image", "fixbot-sandbox:latest")),
        cpus=str(docker_raw.get("cpus", "1.0")),
        memory=str(docker_raw.get("memory", "512m")),
        pids_limit=int(docker_raw.get("pids_limit", 128)),
        timeout_seconds=int(docker_raw.get("timeout_seconds", 60)),
    )

    sandbox_mode = str(fb.get("sandbox", "docker")).strip().lower()
    if sandbox_mode not in {"docker", "local"}:
        raise ValueError(f"Invalid sandbox mode {sandbox_mode!r}. Must be 'docker' or 'local'.")

    return FixBotConfig(
        provider=str(fb.get("provider", "groq")).strip().lower(),
        repo_visibility=str(fb.get("repo_visibility", "public")).strip().lower(),
        sandbox=sandbox_mode,
        max_steps=int(fb.get("max_steps", 8)),
        max_total_tokens=int(fb.get("max_total_tokens", 24000)),
        max_cost_usd=float(fb.get("max_cost_usd", 0.0)),
        max_wall_seconds=int(fb.get("max_wall_seconds", 300)),
        max_diff_lines=int(fb.get("max_diff_lines", 120)),
        localize_top_k=int(fb.get("localize_top_k", 6)),
        localize_max_tokens=int(fb.get("localize_max_tokens", 2500)),
        cache_enabled=bool(fb.get("cache_enabled", True)),
        cache_path=str(fb.get("cache_path", ".fixbot_cache.sqlite")),
        runs_dir=str(fb.get("runs_dir", ".fixbot_runs")),
        docker=docker_cfg,
        providers=providers,
    )
