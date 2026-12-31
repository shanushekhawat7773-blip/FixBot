"""Command-line interface for FixBot."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import httpx

from fixbot import __version__
from fixbot.agent import FixBotAgent
from fixbot.config import load_config
from fixbot.eval_harness import evaluate_manifest, format_comparison_delta, format_eval_report
from fixbot.privacy import PrivacyPolicyError
from fixbot.sandbox import docker_is_available


def _probe_ollama(base_url: str) -> str:
    """Check if local Ollama server is reachable without crashing or hanging."""
    tags_url = base_url.replace("/v1", "").rstrip("/") + "/api/tags"
    is_loopback = any(h in tags_url for h in ("://127.0.0.1", "://localhost", "://[::1]"))
    try:
        with httpx.Client(timeout=1.5, trust_env=(not is_loopback)) as client:
            resp = client.get(tags_url)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            return f"ONLINE ({len(models)} models: {', '.join(models[:4]) or 'none'})"
        return f"HTTP {resp.status_code}"
    except httpx.HTTPError:
        return "OFFLINE"


def _cmd_init(args: argparse.Namespace) -> int:
    dest = Path(args.output)
    if dest.exists() and not args.force:
        print(f"Refusing to overwrite existing {dest}. Pass --force to replace.", file=sys.stderr)
        return 1
    example = Path("fixbot.example.toml")
    if example.exists():
        shutil.copyfile(example, dest)
    else:
        dest.write_text(
            '[fixbot]\nprovider = "groq"\nrepo_visibility = "public"\nsandbox = "docker"\n',
            encoding="utf-8",
        )
    print(f"Created {dest}. Edit `provider`, `repo_visibility`, and `sandbox` as needed.")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    chosen = args.provider or cfg.provider
    print(f"FixBot v{__version__}")
    print(f"  Python:           {sys.version.split()[0]}")
    print(f"  Provider:         {chosen}")
    print(f"  Repo visibility:  {cfg.repo_visibility}")
    print(f"  Sandbox mode:     {cfg.sandbox}")
    print(f"  Docker available: {docker_is_available()}")

    try:
        pcfg = cfg.validate_privacy(args.provider)
        print(f"  Privacy gate:     OK ({pcfg.name}, trains_on_data={pcfg.trains_on_data})")
        if pcfg.trains_on_data and cfg.repo_visibility == "public":
            print(
                "  Privacy note:     Provider may train on inputs (allowed only for PUBLIC repos)."
            )
    except PrivacyPolicyError as exc:
        print(f"  Privacy gate:     BLOCKED - {exc}", file=sys.stderr)
        return 2

    if pcfg.name == "ollama":
        print(f"  Ollama status:    {_probe_ollama(pcfg.base_url)}")
    elif pcfg.api_key_env:
        present = bool(os.environ.get(pcfg.api_key_env, "").strip())
        print(f"  Env key {pcfg.api_key_env}: {'SET' if present else 'NOT SET'}")
    else:
        print("  Env key:          not required")

    if cfg.sandbox == "docker" and not docker_is_available():
        print(
            "  Sandbox note:     Install Docker, or pass `--sandbox local` (less isolated fallback)."
        )
    return 0


def _print_result(res_dict: dict[str, object], as_json: bool) -> None:
    if as_json:
        print(json.dumps(res_dict, indent=2))
        return
    success = bool(res_dict["success"])
    status = "FIXED" if success else f"FAILED ({res_dict['reason']})"
    usage = res_dict["usage"]
    assert isinstance(usage, dict)
    print(f"\n=== FixBot Result: {status} ===")
    print(f"Run ID:      {res_dict['run_id']}")
    print(
        f"Provider:    {res_dict['provider']} / {res_dict['model']} | sandbox={res_dict['sandbox_kind']}"
    )
    print(
        f"Usage:       steps={usage['steps']} | tokens={usage['total_tokens']} "
        f"(cache_hits={usage['cache_hits']}) | cost=${usage['cost_usd']:.6f} | "
        f"time={usage['elapsed_seconds']}s"
    )
    print(f"Explanation: {res_dict['explanation']}")
    warnings_obj = res_dict.get("warnings")
    if isinstance(warnings_obj, list):
        for warning in warnings_obj:
            print(f"WARNING:     {warning}")
    if res_dict.get("diff"):
        header = (
            "--- Proposed Diff (human approval required; NOT applied or pushed) ---"
            if success
            else "--- Attempted Diff (FAILED verification; do NOT apply blindly) ---"
        )
        print(f"\n{header}")
        print(res_dict["diff"])
    if res_dict.get("diff_path"):
        print(f"Saved patch: {res_dict['diff_path']}")
        if success:
            print(f'Review & apply manually: git apply "{res_dict["diff_path"]}"')
    print(f"Audit log:   {res_dict['log_path']}")


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    agent = FixBotAgent(cfg)
    result = agent.run(
        repo_path=args.repo,
        test_cmd=args.test_cmd,
        full_test_cmd=args.full_test_cmd,
        provider_override=args.provider,
        sandbox_override=args.sandbox,
    )
    _print_result(result.to_dict(), args.json)
    return 0 if result.success else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    agent = FixBotAgent(cfg)
    result = agent.resume(
        run_id=args.run_id,
        provider_override=args.provider,
        sandbox_override=args.sandbox,
    )
    _print_result(result.to_dict(), args.json)
    return 0 if result.success else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    manifest = (
        Path(args.manifest) if args.manifest else Path("benchmarks") / f"{args.split}_bugs.jsonl"
    )
    if not manifest.exists():
        print(f"Benchmark manifest not found: {manifest}", file=sys.stderr)
        return 1

    modes = ["baseline", "agent"] if args.mode == "compare" else [args.mode]
    summaries = []
    for m in modes:
        summary = evaluate_manifest(
            cfg,
            manifest,
            mode=m,
            split=args.split,
            provider_override=args.provider,
            sandbox_override=args.sandbox,
            disable_cache=args.no_cache,
        )
        summaries.append(summary)
        if not args.json:
            print(format_eval_report(summary))
            print()

    if len(summaries) == 2 and not args.json:
        print(format_comparison_delta(summaries[0], summaries[1]))
        print()

    if args.save_report:
        out_path = Path(args.save_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8"
        )
        if not args.json:
            print(f"Saved evaluation report: {out_path}")

    if args.json:
        print(json.dumps([s.to_dict() for s in summaries], indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fixbot",
        description="Zero-cost, safety-first Python test-fixing agent (never auto-merges or pushes).",
    )
    parser.add_argument("--version", action="version", version=f"fixbot {__version__}")
    parser.add_argument("--config", default=None, help="Path to fixbot.toml (optional)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a starter fixbot.toml config file")
    p_init.add_argument("--output", default="fixbot.toml")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_check = sub.add_parser(
        "check", help="Validate config, privacy gate, env keys, Docker, and Ollama"
    )
    p_check.add_argument("--provider", default=None)
    p_check.set_defaults(func=_cmd_check)

    p_run = sub.add_parser("run", help="Fix a failing test on a copy of a Python repository")
    p_run.add_argument("--repo", required=True, help="Path to repository")
    p_run.add_argument(
        "--test-cmd", required=True, help="Failing test command (e.g. pytest tests/test_x.py)"
    )
    p_run.add_argument(
        "--full-test-cmd", default=None, help="Full suite command (default: same as --test-cmd)"
    )
    p_run.add_argument("--provider", default=None, help="Override configured provider")
    p_run.add_argument(
        "--sandbox", choices=["docker", "local"], default=None, help="Override sandbox mode"
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output")
    p_run.set_defaults(func=_cmd_run)

    p_resume = sub.add_parser("resume", help="Resume an interrupted run from its checkpoint")
    p_resume.add_argument("--run-id", required=True)
    p_resume.add_argument("--provider", default=None)
    p_resume.add_argument("--sandbox", choices=["docker", "local"], default=None)
    p_resume.add_argument("--json", action="store_true")
    p_resume.set_defaults(func=_cmd_resume)

    p_eval = sub.add_parser("eval", help="Run benchmark evaluation (dev or unseen split)")
    p_eval.add_argument("--split", choices=["dev", "unseen"], default="dev")
    p_eval.add_argument("--manifest", default=None, help="Custom JSONL manifest path")
    p_eval.add_argument("--mode", choices=["baseline", "agent", "compare"], default="compare")
    p_eval.add_argument("--provider", default=None, help="Override configured provider")
    p_eval.add_argument("--sandbox", choices=["docker", "local"], default=None)
    p_eval.add_argument(
        "--no-cache", action="store_true", help="Bypass SQLite cache for fresh measurements"
    )
    p_eval.add_argument("--save-report", default=None, help="Save JSON report to path")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
