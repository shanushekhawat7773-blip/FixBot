"""Execution sandboxes: Docker (strictly isolated) and explicit local dev fallback."""

from __future__ import annotations

import difflib
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Final

from fixbot.config import DockerConfig
from fixbot.privacy import strip_sensitive_env
from fixbot.types import CommandResult

_COPY_IGNORE_NAMES: Final[set[str]] = {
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
    ".tox",
    ".nox",
    ".fixbot_runs",
    ".fixbot_cache.sqlite",
    ".fixbot_cache.sqlite-journal",
    ".fixbot_cache.sqlite-wal",
    ".fixbot_cache.sqlite-shm",
}

_MAX_CAPTURED_CHARS: Final[int] = 200_000


class SandboxError(RuntimeError):
    """Raised when a sandbox cannot be initialized or executed safely."""


def _copy_ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in _COPY_IGNORE_NAMES or name.endswith(".egg-info")}


def _force_remove_readonly(func, path: str, _exc: BaseException) -> None:  # type: ignore[no-untyped-def]
    """Windows-safe rmtree handler for read-only repository files."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _cap_output(text: str, limit: int = _MAX_CAPTURED_CHARS) -> str:
    """Keep both head and tail of huge outputs so tracebacks and summaries survive."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.35)
    tail = limit - head - 80
    omitted = len(text) - head - tail
    return (
        f"{text[:head]}\n\n"
        f"... [FixBot truncated {omitted} chars of runaway output] ...\n\n"
        f"{text[-tail:]}"
    )


def copy_repository(source_repo: Path, dest_dir: Path) -> Path:
    """Copy a repository into an isolated workspace directory (never mutating source)."""
    src = source_repo.resolve()
    if not src.is_dir():
        raise SandboxError(f"Repository path does not exist or is not a directory: {src}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir, onexc=_force_remove_readonly)
    shutil.copytree(src, dest_dir, ignore=_copy_ignore, symlinks=False)
    return dest_dir.resolve()


def _snapshot_text_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if any(part in _COPY_IGNORE_NAMES or part.endswith(".egg-info") for part in rel.parts):
            continue
        rel_str = str(rel).replace("\\", "/")
        try:
            files[rel_str] = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
    return files


def compute_unified_diff(baseline_dir: Path, work_dir: Path) -> tuple[str, list[str], int]:
    """Compute a clean, git-style unified diff between baseline copy and modified workspace."""
    before = _snapshot_text_files(baseline_dir)
    after = _snapshot_text_files(work_dir)
    all_paths = sorted(set(before) | set(after))

    diff_chunks: list[str] = []
    modified_files: list[str] = []
    changed_lines = 0

    for rel in all_paths:
        old_text = before.get(rel)
        new_text = after.get(rel)
        if old_text == new_text:
            continue
        modified_files.append(rel)
        old_lines = (old_text or "").splitlines(keepends=True)
        new_lines = (new_text or "").splitlines(keepends=True)
        fromfile = f"a/{rel}" if old_text is not None else "/dev/null"
        tofile = f"b/{rel}" if new_text is not None else "/dev/null"
        unified = list(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile))
        for line in unified:
            if (line.startswith("+") and not line.startswith("+++")) or (
                line.startswith("-") and not line.startswith("---")
            ):
                changed_lines += 1
        chunk = "".join(unified)
        if chunk and not chunk.endswith("\n"):
            chunk += "\n"
        diff_chunks.append(chunk)

    return "".join(diff_chunks), modified_files, changed_lines


def split_command(command: str) -> list[str]:
    """Split a test command safely into argv without invoking a shell.

    Strips matching outer quotes on Windows where `shlex.split(..., posix=False)`
    otherwise leaves literal quotes around arguments like `-k "foo bar"`.
    """
    is_posix = os.name != "nt"
    parts = shlex.split(command, posix=is_posix)
    if not is_posix:
        cleaned: list[str] = []
        for part in parts:
            if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}:
                cleaned.append(part[1:-1])
            else:
                cleaned.append(part)
        parts = cleaned
    if not parts:
        raise SandboxError("Test command cannot be empty.")
    return parts


class SandboxRunner(ABC):
    """Abstract command execution environment operating on a repository copy."""

    kind: str

    @abstractmethod
    def run(
        self, work_dir: Path, command: str, *, timeout_seconds: int | None = None
    ) -> CommandResult:
        """Execute command inside the sandbox against work_dir."""


def docker_is_available() -> bool:
    """Return True if the `docker` binary exists and responds to `docker info`."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _cleanup_docker_container(container_name: str) -> None:
    """Force-remove a timed-out Docker container so untrusted code cannot linger."""
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


class DockerSandbox(SandboxRunner):
    """Strictly isolated Docker sandbox: no network, capped CPU/memory/PIDs/time, no secrets."""

    kind = "docker"

    def __init__(self, config: DockerConfig) -> None:
        self.config = config
        if shutil.which("docker") is None:
            raise SandboxError(
                "Docker is not installed or not on PATH. Install Docker to run with sandbox='docker', "
                "or explicitly pass --sandbox local (less isolated dev fallback)."
            )

    def build_docker_args(
        self,
        work_dir: Path,
        command: str,
        *,
        container_name: str | None = None,
    ) -> list[str]:
        """Build locked-down `docker run` argument vector."""
        argv = split_command(command)
        mount_src = str(work_dir.resolve())
        name = container_name or f"fixbot-{uuid.uuid4().hex[:12]}"
        return [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--cpus",
            self.config.cpus,
            "--memory",
            self.config.memory,
            "--pids-limit",
            str(self.config.pids_limit),
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--workdir",
            "/workspace",
            "--volume",
            f"{mount_src}:/workspace:rw",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTHONUNBUFFERED=1",
            "--env",
            "PYTHONPATH=/workspace/src:/workspace",
            self.config.image,
            *argv,
        ]

    def run(
        self, work_dir: Path, command: str, *, timeout_seconds: int | None = None
    ) -> CommandResult:
        timeout = max(1, int(timeout_seconds or self.config.timeout_seconds))
        container_name = f"fixbot-{uuid.uuid4().hex[:12]}"
        docker_cmd = self.build_docker_args(work_dir, command, container_name=container_name)
        start = time.monotonic()
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=strip_sensitive_env(dict(os.environ)),
                check=False,
            )
            return CommandResult(
                exit_code=proc.returncode,
                stdout=_cap_output(proc.stdout),
                stderr=_cap_output(proc.stderr),
                timed_out=False,
                duration_seconds=round(time.monotonic() - start, 3),
                sandbox_kind=self.kind,
            )
        except subprocess.TimeoutExpired as exc:
            _cleanup_docker_container(container_name)
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return CommandResult(
                exit_code=-1,
                stdout=_cap_output(stdout),
                stderr=_cap_output(stderr)
                + f"\n[FixBot] Docker sandbox timed out after {timeout}s (container killed).",
                timed_out=True,
                duration_seconds=round(time.monotonic() - start, 3),
                sandbox_kind=self.kind,
            )
        except OSError as exc:
            raise SandboxError(f"Failed to execute Docker sandbox: {exc}") from exc


class LocalSubprocessSandbox(SandboxRunner):
    """Explicit opt-in local fallback (NO network/CPU/memory isolation; strips secrets)."""

    kind = "local"

    def __init__(self, timeout_seconds: int = 60) -> None:
        self.timeout_seconds = timeout_seconds

    def run(
        self, work_dir: Path, command: str, *, timeout_seconds: int | None = None
    ) -> CommandResult:
        timeout = max(1, int(timeout_seconds or self.timeout_seconds))
        argv = split_command(command)
        if argv[0] in {"pytest", "pytest.exe"}:
            argv = [sys.executable, "-m", "pytest", *argv[1:]]
        elif argv[0] in {"python", "python3"}:
            argv = [sys.executable, *argv[1:]]

        env = strip_sensitive_env(dict(os.environ))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        ws = str(work_dir.resolve())
        existing_pp = env.get("PYTHONPATH", "")
        src_dir = work_dir.resolve() / "src"
        pp_parts = [p for p in (str(src_dir) if src_dir.is_dir() else "", ws, existing_pp) if p]
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)

        start = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=ws,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                check=False,
            )
            return CommandResult(
                exit_code=proc.returncode,
                stdout=_cap_output(proc.stdout),
                stderr=_cap_output(proc.stderr),
                timed_out=False,
                duration_seconds=round(time.monotonic() - start, 3),
                sandbox_kind=self.kind,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return CommandResult(
                exit_code=-1,
                stdout=_cap_output(stdout),
                stderr=_cap_output(stderr)
                + f"\n[FixBot] Local command timed out after {timeout}s.",
                timed_out=True,
                duration_seconds=round(time.monotonic() - start, 3),
                sandbox_kind=self.kind,
            )
        except OSError as exc:
            raise SandboxError(f"Failed to execute local command {argv!r}: {exc}") from exc


def create_sandbox(mode: str, docker_config: DockerConfig) -> SandboxRunner:
    """Instantiate the requested sandbox runner honestly (no silent downgrade)."""
    normalized = mode.strip().lower()
    if normalized == "docker":
        return DockerSandbox(docker_config)
    if normalized == "local":
        return LocalSubprocessSandbox(timeout_seconds=docker_config.timeout_seconds)
    raise SandboxError(f"Unknown sandbox mode {mode!r}. Use 'docker' or 'local'.")
