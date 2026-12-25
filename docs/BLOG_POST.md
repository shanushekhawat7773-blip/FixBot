# Building FixBot on a ₹0 Student Budget (Without Lying to Developers)

Most weekend AI coding-agent demos cheat in three quiet ways:

1. They burn paid API credits on giant prompts pasting entire repositories.
2. They tell the model *"please don't edit tests"* in a system prompt—and act surprised when it adds `@pytest.mark.skip`.
3. They cherry-pick one lucky run and publish zero numbers on failure modes, tokens, or privacy.

I wanted **FixBot**—an open-source Python test-fixing agent—to be small enough that a student can understand every single line, cheap enough to run for **₹0**, and strict enough that real developers could actually review its diffs.

---

## The Constraints That Actually Shaped the Design

### 1. Free tiers force you to engineer for token survival
When your budget is ₹0 with no credit card:
- **OpenRouter `:free`** gives 20 RPM and **50 requests/day** on accounts under $10 all-time credits.
- **Groq free tier** is fast and generous on RPM, but tight on tokens per minute (~8K TPM typical, varies by model).
- **Gemini AI Studio free tier** resets daily at 00:00 PT, **and outside the EEA/UK/Switzerland Google may use free-tier prompts/outputs to improve models**.
- **Ollama** is truly private and unlimited, but completely bounded by your laptop RAM/GPU (a 9.6 GB model will thrash a 7.4 GB laptop!).

So instead of dumping whole files into the LLM, FixBot runs a **traceback + Python `ast` localizer** *before* the very first model call. It parses tracebacks for file/line hints, slices exact functions/methods with line numbers, scores them against error identifiers, and packs top-K snippets under a hard token budget. Combined with a **SQLite response cache** and polite **`Retry-After` exponential backoff**, retries don't torch your daily quota.

### 2. Rules in prompts are wishes; rules in code are guarantees
Every important invariant in FixBot is enforced mechanically:
- **Privacy gate:** If `repo_visibility = "private"`, FixBot *refuses to start* with `trains_on_data = true` providers (Gemini free tier, unverified OpenRouter `:free` models) before making any HTTP call.
- **Test-integrity guard:** Before the agent starts, FixBot SHA-256 hashes every test file and config (`tests/**`, `test_*.py`, `conftest.py`, `pytest.ini`, `pyproject.toml`). `edit_file` refuses protected paths, rejects syntax-breaking edits via `ast.parse`, and every final diff is scanned for `pytest.mark.skip`, `xfail`, `unittest.skip`, `sys.exit(0)`, and `os._exit(`.
- **Prompt-injection fencing:** Every file read, search hit, and test log is wrapped in `<untrusted_repo_data source="...">` tags with closing-tag escaping.
- **No secret leakage:** API keys are read only from environment variables, stripped from container/subprocess environments, and regex-scrubbed from JSONL audit logs.
- **Full-suite verification:** Passing the failing test alone doesn't count. FixBot runs `--full-test-cmd` and rejects regressions explicitly as `reason = "regression"`.
- **Human in the loop:** FixBot works on a *copy* of the repository, saves `fix.patch`, and never merges, commits, or pushes.

---

## Honest Evaluation: What Is Proven vs. Not Yet Measured

I refuse to invent benchmark numbers. Here is the exact split of what is verified today:

### Verified Locally (Deterministic Suite)
- **33/33 automated tests pass** (`pytest -v`) covering:
  - Privacy blocks & secret redaction (`AIza...`, `gsk_...`, `sk-or-v1-...`, `ghp_...`, `Bearer ...`)
  - SQLite cache hit/miss round-trip
  - AST localizer ranking (including syntax-broken files)
  - Mechanical test-file modification/deletion/skip-injection detection
  - Docker CLI hardening flags (`--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--cpus`, `--memory`, `--pids-limit`)
  - Exact search/replace, path-traversal blocking, and AST syntax rejection
  - HTTP `429` `Retry-After` backoff & exhaustion handling
  - OpenAI-compatible (Groq/OpenRouter/Ollama) and Gemini REST payload parsing via `httpx.MockTransport`
  - Full agent loop: fixes bug without mutating source repo, catches full-suite regressions, enforces `max_steps`, checkpoints on `429`, resumes cleanly, and blocks private repos on training-enabled providers
  - Evaluation harness aggregation and CLI smoke tests

### Pending Real-World Measurements (Run on Your Machine)
- **Live Docker run:** Docker is not installed on the build machine, so container isolation flags are unit-tested while integration tests used the explicit `--sandbox local` fallback.
- **Real LLM benchmark (`dev_bugs.jsonl` vs `unseen_bugs.jsonl`):** Sample size `n = 7` dev bugs + `n = 7` held-out unseen bugs are committed and ready. Fill in real results below **only after running** `fixbot eval --split dev --mode compare` and `fixbot eval --split unseen --mode compare` with your own provider key:

| Split | Mode | Sample Size (`n`) | Success Rate | Mean Tokens | Mean Time | Total Cost | Top Failure Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dev` | `baseline` | 7 | *TBD — run locally* | *TBD* | *TBD* | \$0.00 | *TBD* |
| `dev` | `agent` | 7 | *TBD — run locally* | *TBD* | *TBD* | \$0.00 | *TBD* |
| `unseen` | `baseline` | 7 | *TBD — run locally* | *TBD* | *TBD* | \$0.00 | *TBD* |
| `unseen` | `agent` | 7 | *TBD — run locally* | *TBD* | *TBD* | \$0.00 | *TBD* |

---

## Next Improvements Worth Measuring Against This Baseline
1. Grow `dev` and `unseen` splits from real GitHub issues (e.g., 20–50 Python bugs) rather than synthetic mini-repos.
2. Add **import-graph neighbor expansion** in `localizer.py` for bugs whose root cause lives in a helper module one hop away from the traceback.
3. Add **per-model TPM sliding-window throttling** so Groq runs stay comfortably under minute caps without even hitting `429`.
4. Add a **multi-file patch rollback** if step 2 breaks syntax or worsens the number of failing tests.

Every one of those changes should earn its keep by beating the baseline on the **unseen** split—not just sounding clever in a README.
