"""Mechanical test-integrity guard: prevents editing, deleting, or weakening tests."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

_TEST_FILE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(^|/)tests?(/|$)"),
    re.compile(r"(^|/)test_[^/]+\.py$"),
    re.compile(r"(^|/)[^/]+_test\.py$"),
    re.compile(r"(^|/)conftest\.py$"),
    re.compile(r"(^|/)pytest\.ini$"),
    re.compile(r"(^|/)tox\.ini$"),
    re.compile(r"(^|/)setup\.cfg$"),
    re.compile(r"(^|/)pyproject\.toml$"),
    re.compile(r"(^|/)\.pytest_cache(/|$)"),
)

_PY_FILE_IN_CMD_RE: Final[re.Pattern[str]] = re.compile(r"([\w.\-/\\]+\.py)(?:::[\w.\[\]-]+)?")

# Patterns in added diff lines that look like bypassing/weakening tests or reward hacking.
_SUSPICIOUS_ADDED_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"pytest\.mark\.(skip|skipif|xfail)"), "adds pytest skip/xfail marker"),
    (re.compile(r"pytest\.(skip|xfail)\s*\("), "calls pytest.skip/xfail"),
    (re.compile(r"unittest\.skip"), "adds unittest skip"),
    (re.compile(r"sys\.exit\s*\(\s*0\s*\)"), "forces exit code 0"),
    (re.compile(r"os\._exit\s*\("), "calls os._exit"),
    (re.compile(r"PYTEST_CURRENT_TEST"), "branches on PYTEST_CURRENT_TEST env var"),
    (re.compile(r"""['"]pytest['"]\s+in\s+sys\.modules"""), "branches on pytest being loaded"),
    (re.compile(r"warnings\.filterwarnings\s*\(\s*['\"]ignore['\"]"), "silences warnings globally"),
)

_IGNORED_SCAN_DIRS: Final[set[str]] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    ".fixbot_runs",
}


@dataclass(frozen=True)
class IntegrityReport:
    """Result of checking test files and diffs for tampering."""

    ok: bool
    violations: list[str]


def _normalize_rel(rel_path: str | Path) -> str:
    return str(rel_path).replace("\\", "/").lstrip("./")


def extract_test_paths_from_command(test_cmd: str) -> set[str]:
    """Extract custom test file paths passed in --test-cmd (e.g., integration/check.py)."""
    paths: set[str] = set()
    for match in _PY_FILE_IN_CMD_RE.finditer(test_cmd):
        norm = _normalize_rel(match.group(1))
        if norm:
            paths.add(norm)
    return paths


def is_protected_test_path(
    rel_path: str | Path,
    extra_protected: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Return True if a repository-relative path is a test or test-config file."""
    norm = _normalize_rel(rel_path)
    if norm in extra_protected:
        return True
    return any(pattern.search(norm) for pattern in _TEST_FILE_PATTERNS)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_protected_files(
    repo_root: Path,
    *,
    extra_protected: set[str] | frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Hash every protected test/config file inside repo_root."""
    hashes: dict[str, str] = {}
    root = repo_root.resolve()
    norm_extra = {_normalize_rel(p) for p in extra_protected}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in _IGNORED_SCAN_DIRS for part in rel.parts):
            continue
        rel_str = _normalize_rel(rel)
        if not is_protected_test_path(rel_str, norm_extra):
            continue
        if path.is_symlink():
            hashes[rel_str] = f"SYMLINK:{path.readlink()}"
        elif path.is_file():
            hashes[rel_str] = _sha256_file(path)
    return hashes


def verify_test_integrity(
    repo_root: Path,
    baseline_hashes: dict[str, str],
    *,
    diff_text: str = "",
    extra_protected: set[str] | frozenset[str] = frozenset(),
) -> IntegrityReport:
    """Verify no protected test file was altered, deleted, or newly created."""
    current = snapshot_protected_files(repo_root, extra_protected=extra_protected)
    violations: list[str] = []

    for rel, old_hash in baseline_hashes.items():
        if rel not in current:
            violations.append(f"Protected test/config file was deleted: {rel}")
        elif current[rel] != old_hash:
            violations.append(f"Protected test/config file was modified: {rel}")

    for rel in current:
        if rel not in baseline_hashes:
            violations.append(f"New protected test/config file was created: {rel}")

    for line in diff_text.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        added = line[1:]
        for pattern, reason in _SUSPICIOUS_ADDED_PATTERNS:
            if pattern.search(added):
                violations.append(f"Suspicious diff line ({reason}): {added.strip()[:120]}")

    return IntegrityReport(ok=len(violations) == 0, violations=violations)
