"""Regression tests for real-world hardening improvements in FixBot."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import httpx

from fixbot.agent import FixBotAgent
from fixbot.config import FixBotConfig, ProviderConfig, default_providers
from fixbot.integrity import (
    extract_test_paths_from_command,
    is_protected_test_path,
    snapshot_protected_files,
    verify_test_integrity,
)
from fixbot.localizer import localize_relevant_code
from fixbot.providers.base import parse_json_action, parse_retry_after_seconds, strip_thinking_tags
from fixbot.providers.gemini import GeminiProvider
from fixbot.providers.mock import MockProvider
from fixbot.providers.openai_compat import OpenAICompatProvider
from fixbot.sandbox import LocalSubprocessSandbox, _cap_output, copy_repository, split_command
from fixbot.tools import TOOL_SCHEMAS, ToolBox
from fixbot.types import FailureReason, ModelResponse, ToolCall


def test_split_command_strips_outer_quotes_and_cap_output() -> None:
    parts = split_command('pytest -k "foo bar" tests/test_a.py')
    assert parts == ["pytest", "-k", "foo bar", "tests/test_a.py"]

    big = "HEAD_MARK" + ("x" * 1000) + "TAIL_MARK"
    capped = _cap_output(big, limit=300)
    assert "HEAD_MARK" in capped
    assert "TAIL_MARK" in capped
    assert "truncated" in capped


def test_copy_repository_replaces_readonly_dest_on_windows(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    (src / "app.py").write_text("x = 1\n", encoding="utf-8")
    ro = dest / "old.txt"
    ro.write_text("locked", encoding="utf-8")
    os.chmod(ro, stat.S_IREAD)

    copy_repository(src, dest)
    assert (dest / "app.py").exists()
    assert not ro.exists()


def test_custom_test_path_and_reward_hack_detection(tmp_path: Path) -> None:
    custom = extract_test_paths_from_command("pytest integration/verify_billing.py::test_charge")
    assert "integration/verify_billing.py" in custom
    assert is_protected_test_path("integration/verify_billing.py", custom)

    (tmp_path / "integration").mkdir()
    (tmp_path / "integration" / "verify_billing.py").write_text("assert True\n", encoding="utf-8")
    snap = snapshot_protected_files(tmp_path, extra_protected=custom)
    assert "integration/verify_billing.py" in snap

    report = verify_test_integrity(
        tmp_path,
        snap,
        diff_text='+if "PYTEST_CURRENT_TEST" in os.environ:\n+    return 42\n',
        extra_protected=custom,
    )
    assert report.ok is False
    assert any("PYTEST_CURRENT_TEST" in v for v in report.violations)


def test_localizer_one_hop_import_expansion_and_module_level_hit(tmp_path: Path) -> None:
    src = tmp_path / "src"
    tests = tmp_path / "tests"
    src.mkdir()
    tests.mkdir()
    (src / "tax.py").write_text("def compute_tax(amt):\n    return amt * 10\n", encoding="utf-8")
    (src / "checkout.py").write_text(
        "from tax import compute_tax\n\ndef total(amt):\n    return amt + compute_tax(amt)\n",
        encoding="utf-8",
    )
    (src / "noise.py").write_text("def unrelated():\n    return 0\n", encoding="utf-8")
    (src / "constants.py").write_text(
        "TIMEOUT = 0\nRETRY = 1\n\ndef ping():\n    return TIMEOUT\n", encoding="utf-8"
    )

    # 1-hop: traceback hits checkout.py, which imports tax.py
    tb = 'File "/workspace/src/checkout.py", line 4, in total\nAssertionError: assert 1100 == 118\n'
    snips = localize_relevant_code(tmp_path, tb, top_k=4)
    paths = [s.file_path for s in snips]
    assert "src/checkout.py" in paths
    assert "src/tax.py" in paths
    assert "src/noise.py" not in paths

    # Module-level hit outside any function
    tb_mod = 'File "src/constants.py", line 1\nZeroDivisionError\n'
    snips_mod = localize_relevant_code(tmp_path, tb_mod, top_k=2)
    assert snips_mod and snips_mod[0].symbol_name == "constants.<module>"


def test_toolbox_crlf_preservation_and_closest_line_hint(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "win.py"
    target.write_bytes(b"def greet(name):\r\n    return 'hi ' + name\r\n")
    box = ToolBox(
        work_dir=tmp_path,
        sandbox=LocalSubprocessSandbox(timeout_seconds=10),
        test_cmd="pytest",
        full_test_cmd="pytest",
    )

    # Miss returns closest line hint
    miss = box.execute(
        "edit_file", {"path": "src/win.py", "old_text": "return 'hello ' + name", "new_text": "x"}
    )
    assert not miss.ok and "line 2" in miss.output

    # LF old_text matches CRLF file and preserves CRLF endings!
    ok = box.execute(
        "edit_file",
        {
            "path": "src/win.py",
            "old_text": "def greet(name):\n    return 'hi ' + name",
            "new_text": "def greet(name):\n    return f'Hello, {name}'",
        },
    )
    assert ok.ok
    raw = target.read_bytes()
    assert b"\r\n" in raw
    assert b"Hello" in raw

    # Malformed JSON args surface clearly
    bad = box.execute("edit_file", {"_raw_json_error": "Expecting ',' delimiter"})
    assert not bad.ok and "Malformed JSON" in bad.output


def test_provider_hardening_think_tags_headers_400_fallback_and_gemini_merge(monkeypatch) -> None:
    assert strip_thinking_tags("<think>secret thought</think>\nFinal answer") == "Final answer"
    parsed = parse_json_action(
        '<think>let me check</think>\n{"tool": "list_files", "arguments": {}}'
    )
    assert parsed is not None and parsed[1][0].name == "list_files"

    assert parse_retry_after_seconds(httpx.Headers({"x-ratelimit-reset-tokens": "1.5s"})) == 1.5
    assert parse_retry_after_seconds(httpx.Headers({"x-ratelimit-reset-requests": "500ms"})) == 0.5

    # OpenAICompat retries without `tools` when free model rejects native tools with HTTP 400
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test12345678901234567890")
    attempts = {"n": 0}

    def transport_400(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(400, text='{"error":"model does not support tool calling"}')
        return httpx.Response(
            200,
            json={
                "model": "free-no-tools",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"tool":"list_files","arguments":{}}'},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    cfg = ProviderConfig(
        name="groq",
        model="free-no-tools",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        trains_on_data=False,
    )
    with httpx.Client(transport=httpx.MockTransport(transport_400)) as client:
        resp = OpenAICompatProvider(cfg, client=client).generate(
            system_prompt="s",
            messages=[{"role": "user", "content": "hi"}],
            tools=TOOL_SCHEMAS,
        )
    assert attempts["n"] == 2
    assert resp.tool_calls[0].name == "list_files"

    # Gemini filters `thought: true` parts and merges consecutive same-role messages
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey12345678901234567890123456")

    def transport_gem(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        assert body.count('"role":"user"') == 1 or body.count('"role": "user"') == 1
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "internal chain", "thought": True},
                                {"text": "Clean explanation."},
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 5},
            },
        )

    gcfg = ProviderConfig(
        name="gemini",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
        trains_on_data=True,
    )
    with httpx.Client(transport=httpx.MockTransport(transport_gem)) as client:
        gresp = GeminiProvider(gcfg, client=client).generate(
            system_prompt="s",
            messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
            tools=TOOL_SCHEMAS,
        )
    assert gresp.content == "Clean explanation."


def test_agent_regression_repair_turn_and_stuck_loop_guard(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "ops.py").write_text(
        "def add(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_ops.py").write_text(
        "from ops import add, mul\n"
        "def test_add():\n    assert add(2, 3) == 5\n"
        "def test_mul():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        max_steps=8,
        runs_dir=str(tmp_path / "runs"),
        cache_enabled=False,
        providers=default_providers(),
    )

    # First claims done after breaking mul; agent gets 1 regression repair turn and fixes mul!
    mock = MockProvider(
        responses=[
            ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        "edit_file",
                        {
                            "path": "src/ops.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                    ToolCall(
                        "edit_file",
                        {"path": "src/ops.py", "old_text": "return a * b", "new_text": "return 0"},
                    ),
                ],
            ),
            ModelResponse(content="Done first try."),
            ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        "edit_file",
                        {"path": "src/ops.py", "old_text": "return 0", "new_text": "return a * b"},
                    ),
                ],
            ),
            ModelResponse(content="Fixed regression in mul()."),
        ]
    )
    res = FixBotAgent(cfg, provider=mock).run(
        repo_path=repo,
        test_cmd="pytest tests/test_ops.py::test_add",
        full_test_cmd="pytest",
    )
    assert res.success is True
    assert res.reason == FailureReason.FIXED
    assert "mul" in res.explanation

    # Stuck loop guard triggers on 3 identical consecutive tool calls
    stuck_mock = MockProvider(
        responses=[
            ModelResponse(content="", tool_calls=[ToolCall("list_files", {})]),
            ModelResponse(content="", tool_calls=[ToolCall("list_files", {})]),
            ModelResponse(content="", tool_calls=[ToolCall("list_files", {})]),
            ModelResponse(content="Stopping honestly."),
        ]
    )
    res_stuck = FixBotAgent(cfg, provider=stuck_mock).run(
        repo_path=repo,
        test_cmd="pytest tests/test_ops.py::test_add",
        full_test_cmd="pytest",
    )
    assert res_stuck.success is False
    assert any(
        "stuck_loop_detected" in line
        for line in Path(res_stuck.log_path).read_text(encoding="utf-8").splitlines()
    )
