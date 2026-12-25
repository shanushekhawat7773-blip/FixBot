# FixBot 3-Minute Demo Video Script

**Goal:** Show real developers (and interviewers) *why* FixBot is trustworthy, ₹0-budget friendly, and safety-first—not just another "LLM edits files and prays" script.

---

### 0:00 – 0:25 | The Problem
- **Screen:** Failing `pytest` run on a small Python repo.
- **Say:** "Most toy coding agents burn through free-tier limits in two retries, paste entire repos to APIs that train on your code, and sometimes literally delete failing tests to turn CI green. I built **FixBot** on a ₹0 student budget with mechanical guardrails."

### 0:25 – 0:55 | Zero-Cost & Privacy Gate
- **Screen:** Terminal showing `fixbot.example.toml` and running:
  ```bash
  fixbot check --provider gemini
  ```
  (with `repo_visibility = "private"` showing `Privacy gate: BLOCKED`, then switching to `ollama` or `groq` showing `OK`).
- **Say:** "One TOML file switches between Gemini, Groq, OpenRouter free models, and local Ollama. Keys stay in env vars. If I accidentally mark a repo private and point it at a provider whose free tier may train on my data, FixBot refuses to run before making a single HTTP call."

### 0:55 – 1:45 | AST Localization + Sandboxed Fix
- **Screen:** Side-by-side terminal running `fixbot run` on a buggy repo (e.g., `dev_off_by_one` or your own repo).
- **Point out in real time:**
  1. Works on a **copy** of the repo — original stays untouched.
  2. **AST + traceback localization** picks only the failing function before the first model call (saving free-tier tokens).
  3. **Test-integrity guard** hashes test files and blocks any `edit_file` or `pytest.mark.skip` cheat.
  4. **Full test suite** runs before declaring `FIXED`.
  5. Outputs a small `fix.patch` + short explanation + JSONL audit log. Never merges or pushes.

### 1:45 – 2:20 | Rate Limits & Honest Evaluation
- **Screen:** `events.jsonl` cache hit + `fixbot eval --split dev` output table (with real measured numbers only!).
- **Say:** "Every response is cached in SQLite so retries don't waste daily quotas. Hit a 429? Polite `Retry-After` backoff, then an atomic checkpoint you can resume with `fixbot resume`. And the eval harness separates `dev` bugs from `unseen` bugs, comparing a single-shot baseline against FixBot and printing exact sample size, tokens, time, and failure reasons."

### 2:20 – 2:55 | GitHub Action & Wrap-Up
- **Screen:** `.github/actions/fixbot/action.yml` showing Step Summary diff + artifact upload (no `git push`).
- **Say:** "On GitHub, FixBot posts a reviewable patch artifact for a human to approve—never auto-merging. Everything is open source, typed, tested, and honest about what it can and can't fix."
