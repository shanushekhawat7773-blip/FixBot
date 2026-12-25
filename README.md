# FixBot

A **zero-cost, safety-first** open-source agent that fixes failing tests in Python repositories and outputs a **small, reviewable diff** plus a short explanation.

**FixBot never auto-merges, commits, or pushes.** A human approves every patch.

---

## Architecture

```mermaid
flowchart TD
    A["CLI / GitHub Action<br/>(repo + failing test cmd)"] --> B["Privacy Policy Gate<br/>(blocks training-risk providers on private repos)"]
    B --> C["Isolated Copy<br/>(baseline + mutable work copy)"]
    C --> D["Test Integrity Snapshot<br/>(SHA-256 hashes of tests & configs)"]
    D --> E["Initial Test Run<br/>(Docker: --network none, CPU/mem/PID/time caps)"]
    E --> F["AST + Traceback Localizer<br/>(packs top-K symbols before LLM call)"]
    F --> G["Agent Loop<br/>(max steps / tokens / cost / wall time)"]
    G --> H["SQLite Response Cache<br/>(saves free-tier daily quota)"]
    G --> I["Swappable Providers<br/>(Groq · Gemini · OpenRouter :free · Ollama)"]
    G --> J["Jailed Tools<br/>(list · read · search · edit · run_tests)"]
    J --> K["Syntax + Test-Integrity Guard<br/>(blocks test edits, skips, xfails, path escapes)"]
    G --> L["Atomic Checkpoint & JSONL Log<br/>(secret-redacted, resumable)"]
    L --> M["Final Verification<br/>(diff cap + target test + FULL test suite)"]
    M --> N["fix.patch + explanation + result.json<br/>(human review required)"]
```

---

## Free-Tier Provider Matrix (₹0 Budget)

Checked December 2026. Quotas shift often—always verify in each provider's console before heavy runs.

| Provider | Card needed? | Typical Free Limits | May train on data? | Allowed on `repo_visibility = "private"`? |
| --- | --- | --- | --- | --- |
| **Groq** | No | ~10–30 RPM, ~8K TPM, ~100–1,000 RPD, ~200K TPD | **No** (no default retention; up to 30d abuse logs) | Yes |
| **Ollama** (local) | No | Unlimited API calls; gated by your RAM/GPU | **No** (runs locally) | Yes |
| **Gemini API** (AI Studio) | No | ~5–15 RPM, ~30K–50K TPM, up to ~1,500 RPD (resets 00:00 PT) | **Yes** outside EEA/UK/CH | **Blocked by default** |
| **OpenRouter** (`:free`) | No | **20 RPM, 50 RPD** (<$10 all-time credits) | **Varies by upstream provider** | **Blocked by default** |

Switch providers in **one file** (`fixbot.toml`). Never store API keys in config; use environment variables (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`).

---

## Quickstart

```bash
# 1. Install editable with dev tools
pip install -e ".[dev]"

# 2. Create config (gitignored by default)
fixbot init

# 3. Check config, privacy gate, env keys, and Docker status
fixbot check --provider groq

# 4. Build the isolated Docker sandbox image (recommended)
docker build -f Dockerfile.sandbox -t fixbot-sandbox:latest .

# 5. Run FixBot on a repo (works on a copy, outputs fix.patch + explanation)
export GROQ_API_KEY="your_key_here"   # PowerShell: $env:GROQ_API_KEY="your_key_here"
fixbot run \
  --repo /path/to/repo \
  --test-cmd "pytest tests/test_bug.py" \
  --full-test-cmd "pytest"
```

> **No Docker installed?** Pass `--sandbox local` to use the explicit subprocess fallback. FixBot prints a loud warning because local mode strips secrets and enforces a timeout, **but does not provide network/CPU/memory isolation.** Never use `--sandbox local` on untrusted repositories.

### Resuming an Interrupted Run

If a run hits a `429` rate limit or `Ctrl+C`, FixBot writes an atomic checkpoint:

```bash
fixbot resume --run-id <RUN_ID>
```

### Benchmark Evaluation (Real Results Only)

```bash
# Compare single-shot baseline vs FixBot on the dev split
fixbot eval --split dev --mode compare

# Final held-out evaluation (keep unseen_bugs.jsonl untouched during development!)
fixbot eval --split unseen --mode compare
```

---

## Project Structure

```text
fixbot.example.toml            Single config switching Groq / Gemini / OpenRouter / Ollama
Dockerfile.sandbox             Unprivileged Python sandbox image (--network none)
.github/
  workflows/ci.yml             pytest + ruff + mypy matrix CI
  actions/fixbot/action.yml    GitHub Action (artifact + summary only; never pushes)
benchmarks/
  dev_bugs.jsonl               Development bug suite (7 mini-repo bugs)
  unseen_bugs.jsonl            Held-out unseen bug suite (7 mini-repo bugs)
src/fixbot/
  config.py                    TOML loader & privacy validation
  privacy.py                   Hard private-repo block, secret scrubber, data fencing
  tokens.py                    Token estimation, truncation, cost calculation
  cache.py                     SQLite deterministic response cache
  logger.py                    Secret-redacted JSONL audit logger
  integrity.py                 SHA-256 test-file guard & skip/xfail diff scanner
  localizer.py                 Traceback + Python AST symbol ranker
  sandbox.py                   DockerSandbox + explicit LocalSubprocessSandbox + diffing
  tools.py                     Workspace-jailed list/read/search/edit/run_tests
  providers/                   Groq / OpenRouter / Ollama / Gemini / Mock + Retry-After
  agent.py                     Bounded agent loop + checkpoints + resume + full-suite gate
  baseline.py                  Naive single-shot baseline for fair evaluation
  eval_harness.py              dev/unseen evaluation runner & honest summary formatter
  cli.py                       `fixbot` command-line interface
tests/                         33 unit & integration tests
docs/
  DEMO_SCRIPT.md               3-minute demo video script
  BLOG_POST.md                 Honest technical write-up
```

---

## Security & Quality Guarantees

1. **No test weakening** — `edit_file` refuses test/config files; SHA-256 snapshots verify zero edits/deletes/additions; diff scanning blocks `pytest.mark.skip`, `xfail`, `unittest.skip`, `sys.exit(0)`, and `os._exit(`.
2. **Full test suite gate** — passing the targeted test alone is not enough; FixBot runs `--full-test-cmd` and rejects regressions (`reason = "regression"`).
3. **Untrusted repo data fencing** — every file read, search hit, and test output is wrapped in `<untrusted_repo_data source="...">...</untrusted_repo_data>` with breakout escaping.
4. **No secrets in sandbox or logs** — API keys are stripped from Docker/subprocess environments and regex-scrubbed from every JSONL log line and prompt.
5. **Diff size cap** — patches exceeding `max_diff_lines` (default 120) are rejected as `diff_too_large`.
6. **Honest failure reporting** — outcomes use an explicit taxonomy (`fixed`, `tests_still_failing`, `regression`, `budget_exhausted`, `rate_limited`, `privacy_blocked`, `test_tamper_attempt`, `diff_too_large`, `sandbox_error`, `invalid_output`, `provider_error`, `interrupted`).

---

## Honest Current Status & Limitations

- **Verified locally (no API key required):** `pytest -v` passed **33/33 tests** covering config/privacy gates, secret redaction, fencing, SQLite cache, token estimation, AST + 1-hop import-graph localization, module-level hits, test-integrity guards (including custom test paths & `PYTEST_CURRENT_TEST` reward-hack detection), Docker hardening flags + container timeout kill, Windows read-only cleanup & quote stripping, CRLF-preserving edits with closest-line hints, `<think>` tag stripping, `Retry-After` / `x-ratelimit-reset-*` backoff, HTTP 400 non-tool fallback, Gemini `thought` skipping & turn merging, stuck-loop breaker, regression repair turn, budget exhaustion, checkpoint/resume, eval harness, and CLI.
- **Not yet verified on this machine:**
  - **Live Docker execution** (Docker is not installed in the current environment; `DockerSandbox` argument hardening is unit-tested, while end-to-end tests ran with `--sandbox local`).
  - **Live LLM benchmark numbers** on `dev_bugs.jsonl` / `unseen_bugs.jsonl` (no API keys were configured, and we never fabricate scores—run `fixbot eval` with your own key or local Ollama to collect real numbers).
  - **Local Ollama RAM note:** machines with ~7–8 GB RAM struggle with 9+ GB models like `gemma4:latest`; prefer a smaller coding model (e.g., 3B–7B quantized) or Groq's free tier for fast iteration.
- **Scope limits:** FixBot currently targets Python repos with `pytest`-compatible test commands and single-patch fixes under `max_diff_lines`. Multi-file architectural refactors and flaky tests are outside v0.1 scope.

---

## License

MIT
