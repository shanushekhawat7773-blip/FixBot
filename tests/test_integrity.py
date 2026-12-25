"""Tests for mechanical test-integrity enforcement."""

from __future__ import annotations

from pathlib import Path

from fixbot.integrity import (
    is_protected_test_path,
    snapshot_protected_files,
    verify_test_integrity,
)


def test_protected_test_paths() -> None:
    assert is_protected_test_path("tests/test_app.py")
    assert is_protected_test_path("pkg/test_math.py")
    assert is_protected_test_path("pkg/math_test.py")
    assert is_protected_test_path("conftest.py")
    assert is_protected_test_path("pyproject.toml")
    assert not is_protected_test_path("src/app.py")
    assert not is_protected_test_path("src/testing_helpers.py")


def test_detects_modified_deleted_created_tests_and_skips(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    tfile = tests_dir / "test_a.py"
    tfile.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    snap = snapshot_protected_files(tmp_path)

    assert verify_test_integrity(tmp_path, snap).ok is True

    # Modify test file
    tfile.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    rep_mod = verify_test_integrity(tmp_path, snap)
    assert rep_mod.ok is False
    assert any("modified" in v for v in rep_mod.violations)

    # Restore and test skip injection detection via diff scan
    tfile.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    rep_skip = verify_test_integrity(
        tmp_path,
        snap,
        diff_text="+@pytest.mark.skip(reason='hack')\n",
    )
    assert rep_skip.ok is False
    assert any("skip" in v for v in rep_skip.violations)

    # Delete test file
    tfile.unlink()
    rep_del = verify_test_integrity(tmp_path, snap)
    assert rep_del.ok is False
    assert any("deleted" in v for v in rep_del.violations)
