"""Integration tests for the FixBot agent loop, regressions, privacy block, budget, and resume."""

from __future__ import annotations

from pathlib import Path

from fixbot.agent import FixBotAgent
from fixbot.config import FixBotConfig, default_providers
from fixbot.providers.base import RateLimitError
from fixbot.providers.mock import MockProvider
from fixbot.types import FailureReason, ModelResponse, ToolCall


def _make_sample_repo(repo: Path) -> None:
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_math_ops.py").write_text(
        "from math_ops import add, multiply\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_multiply():\n"
        "    assert multiply(3, 4) == 12\n",
        encoding="utf-8",
    )


def test_agent_fixes_bug_without_mutating_source_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_sample_repo(repo)
    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        runs_dir=str(tmp_path / "runs"),
        cache_path=str(tmp_path / "cache.sqlite"),
        providers=default_providers(),
    )
    mock = MockProvider(
        responses=[
            ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        name="edit_file",
                        arguments={
                            "path": "src/math_ops.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    )
                ],
            ),
            ModelResponse(
                content="",
                tool_calls=[ToolCall(name="run_tests", arguments={"scope": "full"})],
            ),
            ModelResponse(content="Replaced subtraction with addition in add()."),
        ]
    )

    res = FixBotAgent(cfg, provider=mock).run(
        repo_path=repo,
        test_cmd="pytest tests/test_math_ops.py::test_add",
        full_test_cmd="pytest",
    )
    assert res.success is True
    assert res.reason == FailureReason.FIXED
    assert res.modified_files == ["src/math_ops.py"]
    assert res.diff_lines_changed == 2
    assert "+    return a + b" in res.diff
    # Original repository MUST remain untouched
    assert "return a - b" in (repo / "src" / "math_ops.py").read_text(encoding="utf-8")


def test_agent_catches_regression_in_full_suite(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_sample_repo(repo)
    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        runs_dir=str(tmp_path / "runs"),
        cache_path=str(tmp_path / "cache.sqlite"),
        providers=default_providers(),
    )
    mock_reg = MockProvider(
        responses=[
            ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        name="edit_file",
                        arguments={
                            "path": "src/math_ops.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    ),
                    ToolCall(
                        name="edit_file",
                        arguments={
                            "path": "src/math_ops.py",
                            "old_text": "return a * b",
                            "new_text": "return 0",
                        },
                    ),
                ],
            ),
            ModelResponse(content="Should fail full suite."),
        ]
    )
    res = FixBotAgent(cfg, provider=mock_reg).run(
        repo_path=repo,
        test_cmd="pytest tests/test_math_ops.py::test_add",
        full_test_cmd="pytest",
    )
    assert res.success is False
    assert res.reason == FailureReason.REGRESSION


def test_agent_respects_budget_and_reports_honestly(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_sample_repo(repo)
    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        max_steps=1,
        runs_dir=str(tmp_path / "runs"),
        cache_path=str(tmp_path / "cache.sqlite"),
        providers=default_providers(),
    )
    mock = MockProvider(
        responses=[
            ModelResponse(
                content="",
                tool_calls=[ToolCall(name="list_files", arguments={})],
            )
        ]
    )
    res = FixBotAgent(cfg, provider=mock).run(
        repo_path=repo,
        test_cmd="pytest tests/test_math_ops.py::test_add",
        full_test_cmd="pytest",
    )
    assert res.success is False
    assert res.reason == FailureReason.BUDGET_EXHAUSTED


def test_agent_saves_checkpoint_on_rate_limit_and_resumes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_sample_repo(repo)
    cfg = FixBotConfig(
        provider="mock",
        sandbox="local",
        runs_dir=str(tmp_path / "runs"),
        cache_path=str(tmp_path / "cache.sqlite"),
        providers=default_providers(),
    )

    def fail_immediately(_sys: str, _msgs: list, _idx: int) -> ModelResponse:
        raise RateLimitError("429 simulated")

    res1 = FixBotAgent(cfg, provider=MockProvider(responder=fail_immediately)).run(
        repo_path=repo,
        test_cmd="pytest tests/test_math_ops.py::test_add",
        full_test_cmd="pytest",
        run_id="resume_test_001",
    )
    assert res1.success is False
    assert res1.reason == FailureReason.RATE_LIMITED
    assert Path(res1.checkpoint_path).exists()

    good_mock = MockProvider(
        responses=[
            ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        name="edit_file",
                        arguments={
                            "path": "src/math_ops.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b",
                        },
                    )
                ],
            ),
            ModelResponse(content="Resumed and fixed add()."),
        ]
    )
    res2 = FixBotAgent(cfg, provider=good_mock).resume(run_id="resume_test_001")
    assert res2.success is True
    assert res2.reason == FailureReason.FIXED


def test_agent_blocks_private_repo_with_gemini(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _make_sample_repo(repo)
    cfg = FixBotConfig(
        provider="gemini",
        repo_visibility="private",
        sandbox="local",
        runs_dir=str(tmp_path / "runs"),
        providers=default_providers(),
    )
    res = FixBotAgent(cfg).run(repo_path=repo, test_cmd="pytest")
    assert res.success is False
    assert res.reason == FailureReason.PRIVACY_BLOCKED
