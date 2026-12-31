"""Traceback + AST + 1-hop import-graph localizer to save free-tier tokens."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Final

from fixbot.integrity import is_protected_test_path
from fixbot.tokens import estimate_tokens
from fixbot.types import CodeSnippet

_IGNORED_DIRS: Final[set[str]] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    ".fixbot_runs",
    "build",
    "dist",
    ".tox",
    ".nox",
}

_MAX_SOURCE_FILE_BYTES: Final[int] = 256 * 1024

_STOPWORDS: Final[set[str]] = {
    "self",
    "none",
    "true",
    "false",
    "assert",
    "assertionerror",
    "error",
    "exception",
    "traceback",
    "most",
    "recent",
    "call",
    "last",
    "file",
    "line",
    "pytest",
    "test",
    "tests",
    "expected",
    "actual",
    "return",
    "value",
    "type",
    "import",
    "from",
    "with",
    "that",
    "this",
    "have",
    "been",
    "were",
    "failed",
    "failure",
    "passed",
    "workspace",
}

_TRACEBACK_FILE_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:File\s+"([^"]+\.py)",\s+line\s+(\d+))|((?:[\w.\-/\\:]+)\.py):(\d+):"""
)
_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


def extract_traceback_hints(test_output: str) -> tuple[dict[str, set[int]], set[str]]:
    """Extract referenced Python files, line numbers, and identifier keywords."""
    file_lines: dict[str, set[int]] = {}
    for match in _TRACEBACK_FILE_RE.finditer(test_output):
        raw_path = match.group(1) or match.group(3)
        line_str = match.group(2) or match.group(4)
        if not raw_path or not line_str:
            continue
        norm = raw_path.replace("\\", "/")
        if norm.startswith("/workspace/"):
            norm = norm[len("/workspace/") :]
        basename = Path(norm).name
        line_no = int(line_str)
        file_lines.setdefault(norm, set()).add(line_no)
        file_lines.setdefault(basename, set()).add(line_no)

    keywords: set[str] = set()
    for ident in _IDENT_RE.findall(test_output):
        low = ident.lower()
        if low not in _STOPWORDS and not low.startswith("test_"):
            keywords.add(low)
    return file_lines, keywords


def _iter_source_python_files(repo_root: Path) -> list[Path]:
    root = repo_root.resolve()
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink():
            continue
        rel = path.relative_to(root)
        if any(part in _IGNORED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if is_protected_test_path(rel):
            continue
        try:
            if path.stat().st_size > _MAX_SOURCE_FILE_BYTES:
                continue
        except OSError:
            continue
        files.append(path)
    return files


def _matched_lines(rel_norm: str, basename: str, file_lines: dict[str, set[int]]) -> set[int]:
    lines: set[int] = set()
    for hint_path, hint_lines in file_lines.items():
        if hint_path == rel_norm or hint_path.endswith("/" + rel_norm) or hint_path == basename:
            lines.update(hint_lines)
    return lines


def _extract_imported_modules(source: str) -> set[str]:
    """Return lowercase imported module/symbol names via AST for 1-hop graph expansion."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for part in alias.name.split("."):
                    imported.add(part.lower())
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for part in node.module.split("."):
                    imported.add(part.lower())
            for alias in node.names:
                if alias.name != "*":
                    imported.add(alias.name.lower())
    return imported


def _extract_symbol_snippets(
    path: Path,
    rel_norm: str,
    source: str,
    hit_lines: set[int],
) -> list[tuple[str, str, int, int, str]]:
    """Parse Python AST and return (symbol_name, kind, start, end, numbered_code)."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=rel_norm)
    except SyntaxError:
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[:120], start=1))
        return [(path.stem, "module_slice", 1, min(len(lines), 120), numbered)]

    extracted: list[tuple[str, str, int, int, str]] = []
    covered: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or start
            covered.update(range(start, end + 1))
            code = "\n".join(
                f"{idx}: {lines[idx - 1]}" for idx in range(start, min(end, len(lines)) + 1)
            )
            extracted.append((node.name, "function", start, end, code))
        elif isinstance(node, ast.ClassDef):
            covered.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
            methods = [
                n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if methods:
                for method in methods:
                    start = method.lineno
                    end = method.end_lineno or start
                    code = "\n".join(
                        f"{idx}: {lines[idx - 1]}" for idx in range(start, min(end, len(lines)) + 1)
                    )
                    extracted.append((f"{node.name}.{method.name}", "method", start, end, code))
            else:
                start = node.lineno
                end = node.end_lineno or start
                code = "\n".join(
                    f"{idx}: {lines[idx - 1]}" for idx in range(start, min(end, len(lines)) + 1)
                )
                extracted.append((node.name, "class", start, end, code))

    # Capture module-level line hits (constants, regexes, top-level statements)
    uncovered_hits = sorted(ln for ln in hit_lines if 1 <= ln <= len(lines) and ln not in covered)
    if uncovered_hits:
        pivot = uncovered_hits[0]
        start = max(1, pivot - 8)
        end = min(len(lines), pivot + 12)
        code = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))
        extracted.append((f"{path.stem}.<module>", "module_slice", start, end, code))

    if not extracted and lines:
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines[:100], start=1))
        extracted.append((path.stem, "module_slice", 1, min(len(lines), 100), numbered))
    return extracted


def localize_relevant_code(
    repo_root: Path,
    test_output: str,
    *,
    top_k: int = 6,
    max_tokens: int = 2500,
) -> list[CodeSnippet]:
    """Find and pack the most relevant AST symbols before calling the LLM.

    Combines traceback line hits, symbol/keyword scoring, and 1-hop import-graph
    neighbors so bugs in helper modules imported by the traceback file still rank high.
    """
    root = repo_root.resolve()
    file_lines, keywords = extract_traceback_hints(test_output)
    source_files = _iter_source_python_files(root)
    is_tiny_repo = len(source_files) <= 3

    # Pre-read files once and build 1-hop import hints from traceback-hit files
    file_data: list[tuple[Path, str, str, set[int]]] = []
    imported_neighbors: set[str] = set()
    for path in source_files:
        rel_norm = str(path.relative_to(root)).replace("\\", "/")
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hit_lines = _matched_lines(rel_norm, path.name, file_lines)
        file_data.append((path, rel_norm, source, hit_lines))
        if hit_lines:
            imported_neighbors.update(_extract_imported_modules(source))

    # Also inspect imports in traceback-referenced test files
    for test_hint in list(file_lines.keys()):
        if "/" in test_hint or test_hint.endswith(".py"):
            candidate = (root / test_hint).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
            if candidate.is_file() and candidate.stat().st_size <= _MAX_SOURCE_FILE_BYTES:
                try:
                    imported_neighbors.update(
                        _extract_imported_modules(
                            candidate.read_text(encoding="utf-8", errors="replace")
                        )
                    )
                except OSError:
                    pass

    candidates: list[CodeSnippet] = []
    for path, rel_norm, source, hit_lines in file_data:
        stem_low = path.stem.lower()
        file_stem_hit = stem_low in keywords
        import_hop_hit = stem_low in imported_neighbors and not hit_lines

        for symbol_name, kind, start, end, numbered_code in _extract_symbol_snippets(
            path, rel_norm, source, hit_lines
        ):
            score = 0.0
            reasons: list[str] = []

            if any(start <= ln <= end for ln in hit_lines):
                score += 12.0
                reasons.append("traceback line hit")
            elif hit_lines:
                score += 3.0
                reasons.append("same file in traceback")

            if import_hop_hit:
                score += 3.5
                reasons.append("imported by traceback/test (1-hop)")

            sym_parts = [p.lower() for p in re.split(r"[._]", symbol_name) if p and p != "<module>"]
            for part in sym_parts:
                if part in keywords:
                    score += 5.0
                    reasons.append(f"symbol matches '{part}'")
                elif part in imported_neighbors and import_hop_hit:
                    score += 2.0
                    reasons.append(f"imported symbol '{part}'")

            if file_stem_hit:
                score += 1.5
                reasons.append(f"module matches '{path.stem}'")

            code_low = numbered_code.lower()
            token_hits = sum(1 for kw in keywords if kw in code_low)
            if token_hits:
                score += min(token_hits * 0.75, 4.5)
                reasons.append(f"{token_hits} keyword hits")

            line_span = max(1, end - start + 1)
            if line_span > 80:
                score -= 0.5

            if score <= 0.0 and is_tiny_repo:
                score = 0.5
                reasons.append("small-repo fallback")

            if score > 0.0:
                candidates.append(
                    CodeSnippet(
                        file_path=rel_norm,
                        symbol_name=symbol_name,
                        kind=kind,
                        start_line=start,
                        end_line=end,
                        score=round(score, 2),
                        code=numbered_code,
                        reason="; ".join(dict.fromkeys(reasons)),
                    )
                )

    candidates.sort(key=lambda s: (-s.score, s.file_path, s.start_line))

    selected: list[CodeSnippet] = []
    used_tokens = 0
    for snippet in candidates:
        if len(selected) >= top_k:
            break
        snip_tokens = estimate_tokens(snippet.code) + 25
        if selected and used_tokens + snip_tokens > max_tokens:
            continue
        selected.append(snippet)
        used_tokens += snip_tokens

    return selected


def format_snippets_for_prompt(snippets: list[CodeSnippet]) -> str:
    """Format localized AST snippets cleanly for inclusion in a prompt."""
    if not snippets:
        return "(No high-confidence source snippets matched automatically; use search/read tools.)"
    blocks: list[str] = []
    for snip in snippets:
        header = (
            f"### {snip.file_path} :: {snip.symbol_name} "
            f"(lines {snip.start_line}-{snip.end_line}, score={snip.score}, why: {snip.reason})"
        )
        blocks.append(f"{header}\n```python\n{snip.code}\n```")
    return "\n\n".join(blocks)
