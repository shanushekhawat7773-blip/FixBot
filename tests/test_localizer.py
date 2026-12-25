"""Tests for AST + traceback code localizer."""

from __future__ import annotations

from pathlib import Path

from fixbot.localizer import format_snippets_for_prompt, localize_relevant_code


def test_localizer_ranks_traceback_function_first(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "unrelated.py").write_text(
        "def helper_a():\n    return 1\n\ndef helper_b():\n    return 2\n",
        encoding="utf-8",
    )
    (src / "billing.py").write_text(
        "def format_invoice():\n"
        "    return 'ok'\n\n"
        "def calculate_tax(amount: float) -> float:\n"
        "    return amount * 0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_billing.py").write_text(
        "def test_tax():\n    assert calculate_tax(100) == 18\n",
        encoding="utf-8",
    )

    traceback = (
        'File "src/billing.py", line 5, in calculate_tax\n'
        "AssertionError: assert 50.0 == 18\n"
    )
    snippets = localize_relevant_code(tmp_path, traceback, top_k=3, max_tokens=1000)
    assert snippets
    assert snippets[0].file_path == "src/billing.py"
    assert snippets[0].symbol_name == "calculate_tax"
    assert "traceback line hit" in snippets[0].reason
    formatted = format_snippets_for_prompt(snippets)
    assert "calculate_tax" in formatted
    assert "test_billing.py" not in formatted


def test_localizer_handles_syntax_error_file(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def oops(:\n    return 1\n", encoding="utf-8")
    snippets = localize_relevant_code(tmp_path, 'File "broken.py", line 1\nSyntaxError', top_k=2)
    assert len(snippets) == 1
    assert snippets[0].file_path == "broken.py"
