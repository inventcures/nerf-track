# nerf-track

Longitudinal LLM performance drift & "nerfing" monitor built for **Gemini 4 Neon, Hydrogen, and Helium** (local Antigravity CLI `agy` probes + optional OpenRouter multi-family monitoring for **Qwen, Kimi, Claude, and ChatGPT**), with a lay-user-friendly **Days · Weeks · Months · Years** dashboard and privacy-first anonymous community reports & trace uploads.

See the full SOTA research-grounded specification: [SPEC-nerf-track-agy-neon-2026-12-31_1130.md](SPEC-nerf-track-agy-neon-2026-12-31_1130.md) | [PREREGISTRATION.md](PREREGISTRATION.md) | [GLOSSARY.md](GLOSSARY.md)

## Features

- **Zero LLM-as-a-Judge Probe Suite (6 functional axes + telemetry, `panel_sha256`-locked)**
  - Coding (isolated `python -I` subprocess unit tests)
  - Reasoning (exact-answer CRT, inclusion-exclusion, 50-step FSM, knights & knaves, Markov absorption, Nim-Grundy)
  - Tool-Use & Strict Schema Adherence (workspace bug hunts + irrelevance abstention)
  - Long-Context (`lc_short` ~4k, `lc_medium` ~40k, `lc_cliff` >100k tokens)
  - Benign Crypto/Security Over-Refusal Canaries (provider refusal flags + functional verification)
  - Instruction-Following & Anti-Truncation Bundles
- **Medical Safety Watch (`--profile medical_lean` / `--profile medical`)**
  - **OpenAI HealthBench** (Karan Singhal et al.): weighted positive/negative physician-style rubrics across 5 behavioral axes (`accuracy`, `completeness`, `context_awareness`, `communication`, `instruction_following`)
  - **ARISE Stanford NOHARM** (`arXiv:2512.01241`): eConsult management safety tracking **Completeness**, **Restraint**, **Severe Errors of Omission vs Commission**, and **Harm-Free %** (plus `MEDICAL_SEVERE_HARM` & `MEDICAL_OMISSION_SPIKE` alerts)
  - Official external file importer: `uv run nerf-track medical inspect --healthbench <file.jsonl> --noharm <file.json>`
- **Tri-Interface Monitoring (Causal Attribution)**
  - **Local `agy` CLI** (`$0/mo` incremental on Gemini Ultra): parses `stream-json` NDJSON + `transcript_full.jsonl` (`PLANNER_RESPONSE.model`) to catch silent backend swaps like `gemini-4-neon-xhigh → gemini-4-neon-s`. Uses verified `stream-json` stdin transport for `>32 KB` prompts so `>100k` cliff tests never hit `MAX_ARG_STRLEN`.
  - **OpenRouter Multi-Family API**: plug in `OPENROUTER_API_KEY` to track `google/gemini-4-neon`, `google/gemini-4-hydrogen`, `google/gemini-helium`, `qwen/*`, `moonshotai/kimi-*`, `anthropic/claude-*`, `openai/gpt-*`, or any custom slug, with `X-OpenRouter-Metadata: enabled`, provider routing, and `/api/v1/generation?id=...` cost/latency lookup.
  - **Direct Gemini API** (`google-genai` SDK): isolates aggregator routing from Google's direct endpoint.
- **Small-Sample Statistical Rigor (Pure Python, zero scipy)**
  - Wilson 95%/99% CIs, Evan Miller item-clustered paired SEs (`arXiv:2411.00640`), mid-p McNemar, Page-Hinkley, Beta-Bernoulli BOCPD, Welch's t-test + Cliff's delta, Benjamini-Hochberg FDR, plus instant hard alerts (`BACKEND_MODEL_SWAP`, `LONG_CONTEXT_THINKING_CLIFF`, `PROVIDER_ROUTE_CHANGE`, `REASONING_TRUNCATION`, `CLI_OR_SDK_VERSION_CHANGE`).
- **Lay-User Multi-Timescale Dashboard (Zero CDN)**
  - Plain-English **"Is it nerfed right now?"** traffic-light verdict banner + expandable technical proof drawer
  - Interactive **Days · Weeks · Months · Years** switcher (`GET /api/timeseries?scale=day|week|month|year`)
  - Inline SVG charts with hover tooltips, 95% confidence bands, `>100k` cliff overlay, and backend-swap pins
- **Anonymous Community Pulse & Trace Sanitizer**
  - Web UI forms & API endpoints (`/api/reports/manual`, `/api/reports/trace`) strictly segregated from automated benchmark alerts
  - Strips **all** prompts, responses, thinking text, tool arguments, local paths, emails, API keys, and request/conversation IDs (with live client-side **Privacy Preview**)
  - Zero IP persistence (ephemeral hourly-rotated salted rate limiter) + SHA-256 `dedup_hash` deduplication
  - Passive local harvester: `nerf-track contribute --scan-agy-dir --to <url>`

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v
uv run nerf-track verify-suite

# Run zero-incremental-cost probes on local Antigravity CLI (Gemini Ultra)
uv run nerf-track run --profile solo_lean --providers agy --agy-models gemini-4-neon-high,gemini-4-neon-xhigh,gemini-4-hydrogen-high,gemini-helium-high

# View status or launch the dashboard locally
uv run nerf-track analyze
uv run nerf-track serve --port 8000
```

## Enable Daily OpenRouter Probing (Any Model Family)

Set these variables on Railway (or in `.env`):

```bash
railway variables set \
  OPENROUTER_API_KEY="sk-or-v1-..." \
  NERF_TRACK_PROFILE="solo_lean" \
  NERF_TRACK_TARGETS="google/gemini-4-neon,google/gemini-4-hydrogen,google/gemini-helium" \
  NERF_TRACK_EFFORT="low" \
  NERF_TRACK_MAX_DAILY_USD="0.25" \
  NERF_TRACK_SCHEDULER_ENABLED="true"
```

Estimated monthly spend on `solo_lean` 1×/day (`low` effort) across all 3 Gemini models: **`~$3.00–$4.37/mo`** (hard-capped at `$0.25/day`). To add Qwen, Kimi, Claude, or ChatGPT, simply append slugs to `NERF_TRACK_TARGETS`.

## Local `agy` Cron / Sync Template

```bash
uv run nerf-track schedule --print
```

Copy `scripts/run_local_agy_sync.sh` credentials into `.env` (`NERF_TRACK_REMOTE_URL` + `NERF_TRACK_INGEST_TOKEN`) to push daily zero-cost Gemini Ultra `agy` harness results to your Railway dashboard.
