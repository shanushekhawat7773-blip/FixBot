"""Workspace-jailed agent tools with mechanical safety, EOL preservation, and syntax validation."""

from __future__ import annotations

import ast
import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from fixbot.integrity import is_protected_test_path
from fixbot.privacy import fence_untrusted_data, redact_secrets
from fixbot.sandbox import SandboxRunner
from fixbot.tokens import truncate_to_tokens

_IGNORED_DIRS: Final[set[str]] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    ".fixbot_runs",
}

TOOL_SCHEMAS: Final[list[dict[str, Any]]] = [
    {
        "name": "list_files",
        "description": "List files in the repository copy (optionally under a relative directory).",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Relative directory path (default '.')",
                }
            },
        },
    },
    {
        "name": "read_file",
        "description": "Read a line range from a repository file with line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                "end_line": {"type": "integer", "description": "1-based end line (default 200)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_code",
        "description": "Search for a literal or regex pattern across repository source files.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex or text pattern to search for"},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matching lines (default 25)",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Apply a minimal exact search-and-replace edit to a NON-TEST source file. "
            "Refuses test files, non-unique matches, and edits that break Python syntax."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative source file path"},
                "old_text": {
                    "type": "string",
                    "description": "Exact existing snippet (must match once)",
                },
                "new_text": {"type": "string", "description": "Replacement snippet"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run the failing test command (or full suite) inside the sandbox.",
        "parameters": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["target", "full"],
                    "description": "'target' runs the failing test command; 'full' runs the full suite.",
                }
            },
        },
    },
]


@dataclass
class ToolOutcome:
    """Structured result returned from executing a tool."""

    ok: bool
    output: str
    error_kind: str = ""
    tests_passed: bool | None = None
    test_scope: str = ""


def _closest_line_hint(file_text: str, needle: str) -> str:
    """Help a small model recover in 1 turn when old_text didn't match exactly."""
    needle_lines = [ln.strip() for ln in needle.splitlines() if ln.strip()]
    if not needle_lines:
        return ""
    first_target = needle_lines[0]
    src_lines = file_text.splitlines()
    best_ratio = 0.0
    best_lineno = 0
    best_text = ""
    for idx, line in enumerate(src_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        ratio = difflib.SequenceMatcher(None, first_target, stripped).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_lineno = idx
            best_text = line
    if best_ratio >= 0.45 and best_lineno > 0:
        return f" Closest line is line {best_lineno}: `{best_text.strip()[:120]}`."
    return ""


class ToolBox:
    """Executes all FixBot tools strictly jailed inside work_dir."""

    def __init__(
        self,
        *,
        work_dir: Path,
        sandbox: SandboxRunner,
        test_cmd: str,
        full_test_cmd: str,
        extra_secrets: tuple[str, ...] = (),
        extra_protected: set[str] | frozenset[str] = frozenset(),
        max_output_tokens: int = 1200,
    ) -> None:
        self.work_dir = work_dir.resolve()
        self.sandbox = sandbox
        self.test_cmd = test_cmd
        self.full_test_cmd = full_test_cmd
        self.extra_secrets = extra_secrets
        self.extra_protected = frozenset(extra_protected)
        self.max_output_tokens = max_output_tokens

    def _safe_resolve(self, rel_path: str) -> Path:
        if not rel_path or rel_path.strip() == "":
            return self.work_dir
        candidate = (self.work_dir / rel_path).resolve()
        try:
            candidate.relative_to(self.work_dir)
        except ValueError as exc:
            raise PermissionError(f"Path escapes repository sandbox: {rel_path}") from exc
        return candidate

    def _wrap(self, text: str, source: str) -> str:
        scrubbed = redact_secrets(text, extra_secrets=self.extra_secrets)
        trimmed = truncate_to_tokens(scrubbed, self.max_output_tokens)
        return fence_untrusted_data(trimmed, source=source)

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        if "_raw_json_error" in arguments:
            return ToolOutcome(
                ok=False,
                output=f"Malformed JSON arguments for tool '{name}': {arguments['_raw_json_error']}. Keep edits shorter.",
                error_kind="bad_args",
            )
        handlers: dict[str, Callable[..., ToolOutcome]] = {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "search_code": self.search_code,
            "edit_file": self.edit_file,
            "run_tests": self.run_tests,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolOutcome(ok=False, output=f"Unknown tool: {name}", error_kind="unknown_tool")
        try:
            return handler(**arguments)
        except PermissionError as exc:
            return ToolOutcome(ok=False, output=str(exc), error_kind="path_escape")
        except TypeError as exc:
            return ToolOutcome(
                ok=False, output=f"Invalid arguments for {name}: {exc}", error_kind="bad_args"
            )

    def list_files(self, directory: str = ".") -> ToolOutcome:
        target = self._safe_resolve(directory)
        if not target.is_dir():
            return ToolOutcome(
                ok=False, output=f"Directory not found: {directory}", error_kind="not_found"
            )
        items: list[str] = []
        for path in sorted(target.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(self.work_dir)
            if any(part in _IGNORED_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            items.append(str(rel).replace("\\", "/"))
            if len(items) >= 200:
                items.append("... [listing truncated at 200 files]")
                break
        body = "\n".join(items) if items else "(empty directory)"
        return ToolOutcome(ok=True, output=self._wrap(body, source=f"list:{directory}"))

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolOutcome:
        target = self._safe_resolve(path)
        if not target.is_file():
            return ToolOutcome(ok=False, output=f"File not found: {path}", error_kind="not_found")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), max(start, int(end_line)))
        end = min(end, start + 249)
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"# {path} (lines {start}-{end} of {len(lines)})\n"
        return ToolOutcome(ok=True, output=self._wrap(header + "\n".join(numbered), source=path))

    def search_code(self, pattern: str, max_results: int = 25) -> ToolOutcome:
        if not pattern:
            return ToolOutcome(
                ok=False, output="Search pattern cannot be empty.", error_kind="bad_args"
            )
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        hits: list[str] = []
        cap = max(1, min(int(max_results), 50))
        for path in sorted(self.work_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(self.work_dir)
            if any(part in _IGNORED_DIRS or part.endswith(".egg-info") for part in rel.parts):
                continue
            if path.suffix.lower() not in {
                ".py",
                ".toml",
                ".ini",
                ".cfg",
                ".txt",
                ".md",
                ".yaml",
                ".yml",
            }:
                continue
            rel_str = str(rel).replace("\\", "/")
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel_str}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= cap:
                        break
            if len(hits) >= cap:
                break
        body = "\n".join(hits) if hits else "(no matches)"
        return ToolOutcome(ok=True, output=self._wrap(body, source=f"search:{pattern}"))

    def edit_file(self, path: str, old_text: str, new_text: str) -> ToolOutcome:
        target = self._safe_resolve(path)
        rel_str = str(target.relative_to(self.work_dir)).replace("\\", "/")

        if is_protected_test_path(rel_str, self.extra_protected):
            return ToolOutcome(
                ok=False,
                output=f"REFUSED: '{rel_str}' is a protected test/config file. Fix the source code instead.",
                error_kind="test_tamper",
            )
        if not target.is_file():
            return ToolOutcome(
                ok=False, output=f"File not found: {rel_str}", error_kind="not_found"
            )
        if not old_text:
            return ToolOutcome(
                ok=False, output="old_text must be non-empty.", error_kind="bad_args"
            )

        raw_bytes = target.read_bytes()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return ToolOutcome(
                ok=False,
                output=f"REFUSED: '{rel_str}' is not valid UTF-8 text.",
                error_kind="binary_file",
            )

        # Normalize line endings for matching, then restore original EOL style on write.
        has_crlf = "\r\n" in raw_text
        normalized = raw_text.replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        norm_new = new_text.replace("\r\n", "\n")

        count = normalized.count(norm_old)
        if count == 0:
            hint = _closest_line_hint(normalized, norm_old)
            return ToolOutcome(
                ok=False,
                output=f"old_text was not found in '{rel_str}'. Read the file again and copy exact lines.{hint}",
                error_kind="no_match",
            )
        if count > 1:
            return ToolOutcome(
                ok=False,
                output=f"old_text matched {count} times in '{rel_str}'. Include more surrounding lines.",
                error_kind="ambiguous_match",
            )

        updated_norm = normalized.replace(norm_old, norm_new, 1)
        if target.suffix == ".py":
            try:
                ast.parse(updated_norm, filename=rel_str)
            except SyntaxError as exc:
                return ToolOutcome(
                    ok=False,
                    output=f"REFUSED: Edit introduces SyntaxError in '{rel_str}' line {exc.lineno}: {exc.msg}",
                    error_kind="syntax_error",
                )

        final_text = updated_norm.replace("\n", "\r\n") if has_crlf else updated_norm
        target.write_bytes(final_text.encode("utf-8"))
        return ToolOutcome(ok=True, output=f"Edited '{rel_str}' successfully (syntax OK).")

    def run_tests(self, scope: str = "target", timeout_seconds: int | None = None) -> ToolOutcome:
        chosen = "full" if scope == "full" else "target"
        cmd = self.full_test_cmd if chosen == "full" else self.test_cmd
        res = self.sandbox.run(self.work_dir, cmd, timeout_seconds=timeout_seconds)
        status = (
            "PASSED"
            if res.passed
            else ("TIMED_OUT" if res.timed_out else f"FAILED (exit {res.exit_code})")
        )
        body = f"[{chosen} suite] {status} in {res.duration_seconds}s\n{res.combined_output}"
        return ToolOutcome(
            ok=res.passed,
            output=self._wrap(body, source=f"tests:{chosen}"),
            error_kind="" if res.passed else "tests_failed",
            tests_passed=res.passed,
            test_scope=chosen,
        )
