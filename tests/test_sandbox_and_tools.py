"""Tests for Docker argument hardening, working-copy diffing, and jailed tools."""

from __future__ import annotations

from pathlib import Path

from fixbot.config import DockerConfig
from fixbot.sandbox import (
    DockerSandbox,
    LocalSubprocessSandbox,
    compute_unified_diff,
    copy_repository,
)
from fixbot.tools import ToolBox


def test_docker_sandbox_args_lock_down_container(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None
    )
    sb = DockerSandbox(DockerConfig(image="fixbot-sandbox:latest", cpus="1.0", memory="512m"))
    args = sb.build_docker_args(tmp_path, "pytest tests/test_a.py")
    assert "--network" in args and args[args.index("--network") + 1] == "none"
    assert "--read-only" in args
    assert "--cap-drop" in args and "ALL" in args
    assert "--security-opt" in args and "no-new-privileges" in args
    assert "--memory" in args and "512m" in args
    assert "--cpus" in args and "1.0" in args
    assert "--pids-limit" in args


def test_copy_repository_and_unified_diff(tmp_path: Path) -> None:
    src = tmp_path / "repo"
    src.mkdir()
    (src / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    baseline = tmp_path / "baseline"
    work = tmp_path / "work"
    copy_repository(src, baseline)
    copy_repository(src, work)

    (work / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    # Original repo must stay untouched
    assert "a - b" in (src / "app.py").read_text(encoding="utf-8")

    diff, files, changed = compute_unified_diff(baseline, work)
    assert files == ["app.py"]
    assert changed == 2
    assert "-    return a - b" in diff
    assert "+    return a + b" in diff


def test_toolbox_refuses_test_edits_escapes_and_syntax_errors(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def inc(x):\n    return x + 2\n", encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from calc import inc\ndef test_inc():\n    assert inc(1) == 2\n",
        encoding="utf-8",
    )
    box = ToolBox(
        work_dir=tmp_path,
        sandbox=LocalSubprocessSandbox(timeout_seconds=20),
        test_cmd="pytest tests/test_calc.py",
        full_test_cmd="pytest",
    )

    # Path traversal blocked
    esc = box.execute("read_file", {"path": "../../etc/passwd"})
    assert not esc.ok and esc.error_kind == "path_escape"

    # Test edit blocked
    tamper = box.execute(
        "edit_file",
        {"path": "tests/test_calc.py", "old_text": "assert inc(1) == 2", "new_text": "assert True"},
    )
    assert not tamper.ok and tamper.error_kind == "test_tamper"

    # Syntax-breaking edit rejected
    bad_syn = box.execute(
        "edit_file",
        {"path": "src/calc.py", "old_text": "return x + 2", "new_text": "return (x + 1"},
    )
    assert not bad_syn.ok and bad_syn.error_kind == "syntax_error"

    # Valid edit succeeds and tests pass
    good = box.execute(
        "edit_file",
        {"path": "src/calc.py", "old_text": "return x + 2", "new_text": "return x + 1"},
    )
    assert good.ok
    test_res = box.execute("run_tests", {"scope": "full"})
    assert test_res.ok and test_res.tests_passed is True
