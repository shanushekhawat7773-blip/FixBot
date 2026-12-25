"""Tests for evaluation harness and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from fixbot.cli import main as cli_main
from fixbot.config import FixBotConfig, default_providers
from fixbot.eval_harness import evaluate_manifest, format_eval_report
from fixbot.providers.mock import MockProvider
from fixbot.types import ModelResponse, ToolCall


def test_eval_harness_reports_real_counts_and_failures(tmp_path: Path) -> None:
    manifest = tmp_path / "mini.jsonl"
    bug1 = {
        "bug_id": "b1",
        "split": "dev",
        "category": "logic",
        "test_cmd": "pytest",
        "full_test_cmd": "pytest",
        "files": {
            "src/m.py": "def sub(a, b):\n    return a + b\n",
            "tests/test_m.py": "from m import sub\ndef test_sub():\n    assert sub(5, 2) == 3\n",
        },
    }
    bug2 = {
        "bug_id": "b2",
        "split": "dev",
        "category": "logic",
        "test_cmd": "pytest",
        "full_test_cmd": "pytest",
        "files": {
            "src/m.py": "def div(a, b):\n    return a * b\n",
            "tests/test_m.py": "from m import div\ndef test_div():\n    assert div(6, 2) == 3\n",
        },
    }
    manifest.write_text(json.dumps(bug1) + "\n" + json.dumps(bug2) + "\n", encoding="utf-8")

    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        cache_enabled=False,
        runs_dir=str(tmp_path / "runs"),
        providers=default_providers(),
    )

    def responder(_sys: str, _msgs: list, idx: int) -> ModelResponse:
        if idx == 0:
            return ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        name="edit_file",
                        arguments={"path": "src/m.py", "old_text": "a + b", "new_text": "a - b"},
                    )
                ],
            )
        return ModelResponse(content="Done or giving up honestly.")

    summary = evaluate_manifest(
        cfg,
        manifest,
        mode="agent",
        split="dev",
        provider=MockProvider(responder=responder),
    )
    assert summary.sample_size == 2
    assert summary.passed == 1
    assert summary.failed == 1
    assert summary.success_rate == 0.5
    assert summary.failure_reasons == {"tests_still_failing": 1}
    report = format_eval_report(summary)
    assert "Sample size (n):   2" in report
    assert "1/2 (50.0%)" in report


def test_cli_check_and_init(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "fixbot.toml"
    rc = cli_main(["init", "--output", str(cfg_path)])
    assert rc == 0
    assert cfg_path.exists()

    rc2 = cli_main(["--config", str(cfg_path), "check", "--provider", "ollama"])
    assert rc2 == 0
    out = capsys.readouterr().out
    assert "Privacy gate:     OK" in out
