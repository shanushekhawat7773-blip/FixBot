"""Shared data structures and explicit failure taxonomy for FixBot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class FailureReason(StrEnum):
    """Explicit, honest outcome categories."""

    FIXED = "fixed"
    TESTS_STILL_FAILING = "tests_still_failing"
    REGRESSION = "regression"
    BUDGET_EXHAUSTED = "budget_exhausted"
    RATE_LIMITED = "rate_limited"
    PRIVACY_BLOCKED = "privacy_blocked"
    TEST_TAMPER_ATTEMPT = "test_tamper_attempt"
    DIFF_TOO_LARGE = "diff_too_large"
    SANDBOX_ERROR = "sandbox_error"
    NO_RELEVANT_CODE = "no_relevant_code"
    INVALID_OUTPUT = "invalid_output"
    PROVIDER_ERROR = "provider_error"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class ToolCall:
    """A single structured tool invocation requested by a model."""

    name: str
    arguments: dict[str, Any]
    call_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelResponse:
    """Normalized response returned by every model provider."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    model: str = ""
    raw_stop_reason: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class BudgetUsage:
    """Mutable resource counter enforcing hard caps per task."""

    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hits: int = 0
    start_time: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        return data


@dataclass
class CommandResult:
    """Output from running a command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float = 0.0
    sandbox_kind: str = "docker"

    @property
    def combined_output(self) -> str:
        parts = [p for p in (self.stdout, self.stderr) if p]
        return "\n".join(parts)

    @property
    def passed(self) -> bool:
        return (not self.timed_out) and self.exit_code == 0


@dataclass
class CodeSnippet:
    """An AST-extracted code region relevant to a failing test."""

    file_path: str
    symbol_name: str
    kind: str  # "function" | "method" | "class" | "module_slice"
    start_line: int
    end_line: int
    score: float
    code: str
    reason: str


@dataclass
class RunResult:
    """Final structured result of a FixBot task."""

    run_id: str
    success: bool
    reason: FailureReason
    explanation: str
    diff: str = ""
    modified_files: list[str] = field(default_factory=list)
    diff_lines_changed: int = 0
    usage: BudgetUsage = field(default_factory=BudgetUsage)
    provider: str = ""
    model: str = ""
    sandbox_kind: str = ""
    log_path: str = ""
    checkpoint_path: str = ""
    diff_path: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "success": self.success,
            "reason": self.reason.value,
            "explanation": self.explanation,
            "diff": self.diff,
            "modified_files": self.modified_files,
            "diff_lines_changed": self.diff_lines_changed,
            "usage": self.usage.to_dict(),
            "provider": self.provider,
            "model": self.model,
            "sandbox_kind": self.sandbox_kind,
            "log_path": self.log_path,
            "checkpoint_path": self.checkpoint_path,
            "diff_path": self.diff_path,
            "warnings": self.warnings,
        }
