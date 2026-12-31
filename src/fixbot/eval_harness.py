"""Evaluation harness comparing baseline vs FixBot on dev/unseen splits.

Reports ONLY real measured results with sample size, tokens, time, cost, and failure taxonomy.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from fixbot.agent import FixBotAgent
from fixbot.baseline import run_baseline
from fixbot.config import FixBotConfig
from fixbot.providers.base import LLMProvider
from fixbot.sandbox import SandboxRunner
from fixbot.types import RunResult


@dataclass(frozen=True)
class BugCase:
    """Single reproducible bug entry from a benchmark JSONL manifest."""

    bug_id: str
    split: str  # "dev" | "unseen"
    category: str
    test_cmd: str
    full_test_cmd: str
    files: dict[str, str]
    repo_path: str = ""


@dataclass
class EvalSummary:
    """Aggregate metrics over a real benchmark run."""

    mode: str
    split: str
    sample_size: int
    passed: int
    failed: int
    success_rate: float
    total_tokens: int
    mean_tokens: float
    median_tokens: float
    total_time_seconds: float
    mean_time_seconds: float
    total_cost_usd: float
    failure_reasons: dict[str, int]
    cases: list[dict[str, Any]]
    provider: str = ""
    model: str = ""
    sandbox_kind: str = ""
    git_sha: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _current_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def load_bug_cases(manifest_path: str | Path) -> list[BugCase]:
    """Load bug definitions from a JSONL file."""
    path = Path(manifest_path)
    cases: list[BugCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if "bug_id" not in raw or "test_cmd" not in raw:
                raise ValueError(
                    f"Manifest {path}:{line_no} missing required 'bug_id' or 'test_cmd'."
                )
            cases.append(
                BugCase(
                    bug_id=str(raw["bug_id"]),
                    split=str(raw.get("split", "dev")),
                    category=str(raw.get("category", "general")),
                    test_cmd=str(raw["test_cmd"]),
                    full_test_cmd=str(raw.get("full_test_cmd", raw["test_cmd"])),
                    files={str(k): str(v) for k, v in (raw.get("files") or {}).items()},
                    repo_path=str(raw.get("repo_path", "")),
                )
            )
    return cases


def _materialize_case(case: BugCase, tmp_root: Path) -> Path:
    if case.repo_path:
        return Path(case.repo_path).resolve()
    repo_dir = tmp_root / case.bug_id
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in case.files.items():
        dest = repo_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return repo_dir


def summarize_results(
    mode: str,
    split: str,
    results: list[tuple[BugCase, RunResult]],
    *,
    provider: str = "",
    model: str = "",
    sandbox_kind: str = "",
) -> EvalSummary:
    """Compute honest summary statistics with exact sample size."""
    n = len(results)
    passed = sum(1 for _, r in results if r.success)
    failed = n - passed
    tokens_list = [r.usage.total_tokens for _, r in results]
    times_list = [r.usage.elapsed_seconds for _, r in results]
    total_cost = round(sum(r.usage.cost_usd for _, r in results), 6)
    failures = Counter(r.reason.value for _, r in results if not r.success)

    case_rows = [
        {
            "bug_id": case.bug_id,
            "category": case.category,
            "success": res.success,
            "reason": res.reason.value,
            "steps": res.usage.steps,
            "tokens": res.usage.total_tokens,
            "cache_hits": res.usage.cache_hits,
            "cost_usd": round(res.usage.cost_usd, 6),
            "elapsed_seconds": res.usage.elapsed_seconds,
            "diff_lines": res.diff_lines_changed,
        }
        for case, res in results
    ]

    return EvalSummary(
        mode=mode,
        split=split,
        sample_size=n,
        passed=passed,
        failed=failed,
        success_rate=round(passed / n, 4) if n else 0.0,
        total_tokens=sum(tokens_list),
        mean_tokens=round(statistics.mean(tokens_list), 1) if tokens_list else 0.0,
        median_tokens=round(statistics.median(tokens_list), 1) if tokens_list else 0.0,
        total_time_seconds=round(sum(times_list), 3),
        mean_time_seconds=round(statistics.mean(times_list), 3) if times_list else 0.0,
        total_cost_usd=total_cost,
        failure_reasons=dict(sorted(failures.items())),
        cases=case_rows,
        provider=provider,
        model=model,
        sandbox_kind=sandbox_kind,
        git_sha=_current_git_sha(),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def evaluate_manifest(
    config: FixBotConfig,
    manifest_path: str | Path,
    *,
    mode: str = "agent",
    split: str = "dev",
    provider: LLMProvider | None = None,
    provider_override: str | None = None,
    sandbox: SandboxRunner | None = None,
    sandbox_override: str | None = None,
    disable_cache: bool = False,
) -> EvalSummary:
    """Execute FixBot or baseline across all bugs in a JSONL manifest."""
    effective_cfg = replace(config, cache_enabled=False) if disable_cache else config
    pcfg = effective_cfg.validate_privacy(provider_override)
    cases = load_bug_cases(manifest_path)
    results: list[tuple[BugCase, RunResult]] = []

    with tempfile.TemporaryDirectory(prefix="fixbot_eval_") as tmp:
        tmp_root = Path(tmp)
        for case in cases:
            repo_dir = _materialize_case(case, tmp_root)
            if mode == "baseline":
                res = run_baseline(
                    effective_cfg,
                    repo_path=repo_dir,
                    test_cmd=case.test_cmd,
                    full_test_cmd=case.full_test_cmd,
                    provider=provider,
                    sandbox=sandbox,
                    sandbox_override=sandbox_override,
                )
            elif mode == "agent":
                agent = FixBotAgent(effective_cfg, provider=provider, sandbox=sandbox)
                res = agent.run(
                    repo_path=repo_dir,
                    test_cmd=case.test_cmd,
                    full_test_cmd=case.full_test_cmd,
                    provider_override=provider_override,
                    sandbox_override=sandbox_override,
                )
            else:
                raise ValueError(f"Unknown eval mode '{mode}'. Use 'agent' or 'baseline'.")
            results.append((case, res))

    sb_name = sandbox.kind if sandbox is not None else (sandbox_override or effective_cfg.sandbox)
    return summarize_results(
        mode=mode,
        split=split,
        results=results,
        provider=provider.name if provider is not None else pcfg.name,
        model=provider.model if provider is not None else pcfg.model,
        sandbox_kind=sb_name,
    )


def format_comparison_delta(baseline: EvalSummary, agent: EvalSummary) -> str:
    """Format an honest head-to-head delta summary between baseline and agent."""
    rate_delta = (agent.success_rate - baseline.success_rate) * 100.0
    tok_delta = agent.total_tokens - baseline.total_tokens
    time_delta = agent.total_time_seconds - baseline.total_time_seconds
    return "\n".join(
        [
            f"=== Comparison Delta (agent - baseline | split={agent.split}, n={agent.sample_size}) ===",
            f"Success rate delta: {rate_delta:+.1f}% ({baseline.passed}/{baseline.sample_size} -> {agent.passed}/{agent.sample_size})",
            f"Token delta:        {tok_delta:+d} ({baseline.total_tokens} -> {agent.total_tokens})",
            f"Time delta:         {time_delta:+.3f}s ({baseline.total_time_seconds:.3f}s -> {agent.total_time_seconds:.3f}s)",
            f"Cost delta (USD):   ${agent.total_cost_usd - baseline.total_cost_usd:+.6f}",
        ]
    )


def format_eval_report(summary: EvalSummary) -> str:
    """Format an honest, readable evaluation report."""
    meta = f"provider={summary.provider or 'default'} | model={summary.model or 'default'} | sandbox={summary.sandbox_kind or 'default'}"
    if summary.git_sha:
        meta += f" | git={summary.git_sha}"
    lines = [
        f"=== FixBot Evaluation Report ({summary.mode} | split={summary.split}) ===",
        meta,
        f"Sample size (n):   {summary.sample_size}",
        f"Success rate:      {summary.passed}/{summary.sample_size} ({summary.success_rate * 100:.1f}%)",
        f"Tokens (total):    {summary.total_tokens} (mean={summary.mean_tokens}, median={summary.median_tokens})",
        f"Time (total):      {summary.total_time_seconds:.3f}s (mean={summary.mean_time_seconds:.3f}s)",
        f"Cost (total USD):  ${summary.total_cost_usd:.6f}",
        f"Failure reasons:   {summary.failure_reasons or '{}'}",
        "",
        "Per-bug breakdown:",
    ]
    for row in summary.cases:
        status = "PASS" if row["success"] else f"FAIL ({row['reason']})"
        lines.append(
            f"  - {row['bug_id']} [{row['category']}]: {status} | "
            f"steps={row['steps']} | tokens={row['tokens']} | "
            f"time={row['elapsed_seconds']}s | diff={row['diff_lines']}L"
        )
    return "\n".join(lines)
