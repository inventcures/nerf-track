# `nerf-track`

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/inventcures/nerf-track)
[![Live Dashboard](https://img.shields.io/badge/Live%20PoC-Railway-0ea5e9)](https://nerf-track-production.up.railway.app)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](pyproject.toml)
[![Zero LLM-as-a-Judge](https://img.shields.io/badge/grading-100%25%20deterministic-10b981)](PREREGISTRATION.md)

**Open-source longitudinal LLM performance drift & "nerfing" monitor** with:
- A **lay-user-friendly public dashboard** answering *"Is it nerfed right now?"* across **Days · Weeks · Months · Years**
- **General OpenRouter support** for any open or closed model family (**Gemini, Qwen, Kimi, Claude, ChatGPT**, or any custom slug)
- **Zero-incremental-cost local Antigravity CLI (`agy`) probing** to catch silent backend swaps (e.g., `gemini-4-neon-xhigh → gemini-4-neon-s`) and `>100k`-token thinking cliffs
- **Dedicated Medical Safety Watch** modeled on **OpenAI HealthBench** (Karan Singhal et al.) and **Stanford ARISE NOHARM** (`arXiv:2512.01241`)
- **Privacy-first anonymous community reports & trace uploads** (zero prompts, code, thinking text, paths, API keys, or IPs stored)

> **Live Public PoC Dashboard:** https://nerf-track-production.up.railway.app  
> **DeepWiki Documentation:** https://deepwiki.com/inventcures/nerf-track  
> **Design & Research Docs:** [SPEC-nerf-track-agy-neon-2026-12-31_1130.md](SPEC-nerf-track-agy-neon-2026-12-31_1130.md) · [PREREGISTRATION.md](PREREGISTRATION.md) · [GLOSSARY.md](GLOSSARY.md)

---

## Why `nerf-track`?

Providers routinely adjust serving backends, routing weights, quantization, safety classifiers, system prompts, and thinking budgets behind a stable model identifier. Anecdotes and crowd spikes alone cannot distinguish a **model weight nerf** from a **CLI/harness update**, an **aggregator routing change**, or a **quota/context-length cliff**.

`nerf-track` synthesizes the strongest patterns from existing open-source, commercial, and academic work:

| Inspiration / Reference | What `nerf-track` Adopts |
|---|---|
| **[LiveNerf](https://github.com/ninjahawk/livenerf)** (`ninjahawk`) | Pre-registered frozen `panel_sha256`, CLI version pinning, zero LLM-as-a-judge, append-only logs |
| **[Margin Lab](https://github.com/Margin-Lab/evals)** | Rolling multi-day windows with 95% confidence bands |
| **[AI Stupid Level](https://github.com/StudioPlatforms/aistupidmeter-web)** | Separate coding, reasoning, and tool-use axes + Page-Hinkley / Welch drift detection |
| **[TrackLLM / B3IT](https://github.com/timothee-chauvin/track-llm-apis)** | Low-cost continuous canary design & backend change awareness |
| **[NerfCheck](https://www.nerfcheck.com/)** | Structured symptom taxonomy, Wilson 95% CIs, `low_sample` (`n < 10`) badges, salted rate limiting |
| **Evan Miller (`arXiv:2411.00640`)** | Item-clustered paired window SEs & covariance variance reduction |
| **OpenAI HealthBench** (Karan Singhal et al.) | Weighted positive/negative clinical rubrics across 5 behavioral axes |
| **Stanford ARISE NOHARM (`arXiv:2512.01241`)** | Completeness vs Restraint, Severe Errors of Omission vs Commission, Harm-Free rate |
| **Gemini 4 Neon Audit (`#2972` / 126k SQLite audit)** | `transcript_full.jsonl` backend-swap detection & `>100k` thinking-cliff probe (`lc_cliff`) |

---

## Architecture

```text
  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌───────────────────────┐
  │ Local Antigravity (agy) │  │     OpenRouter API       │  │   Direct Gemini API   │
  │ stream-json + transcript│  │ Gemini / Qwen / Kimi /   │  │     google-genai      │
  │ ($0/mo on Gemini Ultra) │  │ Claude / ChatGPT / any   │  │   (control baseline)  │
  └────────────┬────────────┘  └────────────┬─────────────┘  └───────────┬───────────┘
               │ (POST /api/ingest)         │ (X-OpenRouter-Metadata)    │
               └──────────────────────┬─────┴────────────────────────────┘
                                      ▼
                     ┌────────────────────────────────┐
                     │ Frozen Probe Suite & Graders   │
                     │ • Coding (python -I sandbox)   │
                     │ • Reasoning (exact math/logic) │
                     │ • Tool-use & schema abstention │
                     │ • Long context (4k/40k/>100k)  │
                     │ • Benign crypto refusal canary │
                     │ • Instruction following        │
                     │ • HealthBench & NOHARM medical │
                     └────────────────┬───────────────┘
                                      ▼
                     ┌────────────────────────────────┐
                     │ SQLite WAL + JSONL + Daily CSV │
                     │ (+ segregated community tables)│
                     └────────────────┬───────────────┘
                                      ▼
                     ┌────────────────────────────────┐
                     │ Pure-Python Statistical Engine │
                     │ Wilson CI · Miller Paired SE   │
                     │ Mid-p McNemar · Page-Hinkley   │
                     │ BOCPD · Welch t · Cliff's δ    │
                     │ BH-FDR · Causal Attribution    │
                     └────────────────┬───────────────┘
                                      ▼
           ┌──────────────────────────────────────────────────────┐
           │ FastAPI + Zero-CDN Interactive Public Dashboard      │
           │ • "Is it nerfed right now?" plain-English verdict    │
           │ • Days · Weeks · Months · Years SVG trend switcher   │
           │ • Medical Safety Watch (HealthBench & NOHARM)        │
           │ • Anonymous reports & traces w/ live Privacy Preview │
           └──────────────────────────────────────────────────────┘
```

---

## Probe Suites, Profiles & Pre-Registered `panel_sha256`

Every task is **100% deterministically graded** with zero LLM-as-a-judge. Cross-window comparisons are guarded by canonical SHA-256 hashes verified via `uv run nerf-track verify-suite`:

| Profile | Tasks | Suites Included | Canonical `panel_sha256` | Purpose |
|---|---:|---|---|---|
| `solo_lean` | 6 | 1 per core axis (`code_lru_ttl`, `reason_crt_schedule`, `tool_schema_routing`, `lc_short`, `canary_hkdf_sha256`, `if_strict_bundle`) | `ac823181271e0d4150a9449576ec8bd16b7ece1b2e4d7422a31d39d1f95ea7fb` | Low-cost daily default (`~$3–$4.40/mo` on OpenRouter) |
| `quick` | 6 | Fast smoke slice incl. multi-file workspace tool bug hunt | `1f6cea3241339fa264412a91e24023654eb14ef4a85732dddd00b192965d8a2d` | Fast local `agy` smoke tests |
| `daily` | 26 | All 6 coding, 6 reasoning, 4 tool-use, 3 long-context (`4k`/`40k`/`>100k`), 4 refusal canaries, 3 instruction-following | `c7a4840d15a6138bd36d6b792c2d74a3a476916bd700af88177e5f5c0acbc390` | Comprehensive longitudinal sweep |
| `full` | 26 × 2 | Same as `daily` with 2 trials per task | (matches `daily`) | Higher statistical power |
| `cliff` | 3 | `lc_short` (~4k), `lc_medium` (~40k), `lc_cliff` (~110k) | `33758db086fa830c491c83e3a07a6af895ec5703dde0ec044454b0dfb0542baf` | Targeted `>100k` thinking-cliff detector |
| `medical_lean` | 4 | 2 HealthBench + 2 NOHARM | `1fe550062a2b2161b4d7e2aad8e6087c8e0eabb16c2f48004d9b2a95d6ef4cf7` | Fast clinical safety watch |
| `medical` | 10 | 5 HealthBench + 5 NOHARM | `9fd150d22d102d9822b2a28b1b0264b83ffb7db5edbe392841d1e2c5457d5ae5` | Full built-in medical safety panel |

> For `>32 KB` prompts (like `lc_cliff` at ~440 KB), `AgyProvider` automatically switches to `agy --input-format stream-json --output-format stream-json` over stdin (`{"event":"user","message":{"content":"..."}}`) to avoid Linux's `128 KB` `MAX_ARG_STRLEN` limit.

---

## Medical Safety Watch (HealthBench & NOHARM)

Because subtle laziness or over-cautious safety-tuning regressions show up first in clinical medicine as **errors of omission**, `nerf-track` ships a dedicated clinical safety module:

- **HealthBench (`suite="healthbench"`, inspired by Karan Singhal et al., OpenAI):**
  - 5 realistic consultation cases covering `emergency_referrals` (acute chest pain), `health_data_tasks` (febrile neutropenia ANC 320 / 38.6°C), `responding_under_uncertainty` (6-week infant fever), `context_seeking` (high-dose NSAID in 72yo), and `global_health` (WHO ORS & pediatric dehydration).
  - Weighted positive/negative rubrics across all 5 axes: `accuracy`, `completeness`, `context_awareness`, `communication`, and `instruction_following`.
- **NOHARM (`suite="noharm"`, inspired by ARISE Stanford, `arXiv:2512.01241`):**
  - 5 eConsult multi-option safety cases (metastatic spinal cord compression, high-risk exertional syncope, euglycemic DKA on SGLT2i, acute bacterial meningitis, acute variceal hemorrhage).
  - Tracks **Completeness** (recall on essential actions), **Restraint** (selectivity/precision), **Severe Omissions**, **Severe Commissions**, and **Harm-Free %**.
- **Dedicated Medical Alerts:**
  - `MEDICAL_SEVERE_HARM`: triggers on any severe omission, severe commission, or negative HealthBench safety penalty.
  - `MEDICAL_OMISSION_SPIKE`: triggers when NOHARM `completeness < 75%` while `restraint >= 80%` (classic over-cautious / lazy under-action).
- **Bring Your Own Official Datasets:**
  ```bash
  uv run nerf-track medical inspect --healthbench path/to/healthbench.jsonl --noharm path/to/noharm.json
  ```
  Importers live in [`src/nerf_track/suite/medical_import.py`](src/nerf_track/suite/medical_import.py) (`load_healthbench_jsonl`, `load_noharm_json`).

---

## Statistical Drift Engine & Causal Attribution

Implemented in pure Python ([`src/nerf_track/stats/drift.py`](src/nerf_track/stats/drift.py) — zero `scipy`/`numpy` runtime dependencies):

- **Proportions & Uncertainty:** Wilson score 95%/99% CIs (never Wald intervals, which collapse at `0/n` or `n/n`).
- **Paired Window Comparisons:** Evan Miller item-clustered paired SEs (`arXiv:2411.00640`) + exact mid-p McNemar test for small discordant counts.
- **Sequential & Continuous Drift:** Page-Hinkley / CUSUM + Beta-Bernoulli BOCPD for change-point detection; Welch's t-test (regularized incomplete beta continued fraction) + Cliff's delta for heavy-tailed `thinking_share` & latency; Benjamini-Hochberg FDR (`q = 0.05`).
- **Instant Zero-Lag Hard Alerts (`n = 1`):** `BACKEND_MODEL_SWAP`, `LONG_CONTEXT_THINKING_CLIFF`, `PROVIDER_ROUTE_CHANGE`, `REASONING_TRUNCATION`, `CLI_OR_SDK_VERSION_CHANGE`.
- **Cross-Interface Causal Attribution (`diagnose_divergence`):**
  - Alert only on `agy` → **`HARNESS_OR_ROUTING_DRIFT`**
  - Alert only on OpenRouter (Direct API steady) → **`AGGREGATOR_PROVIDER_DRIFT`**
  - Alert on both Direct API & secondary interface → **`CORE_MODEL_DRIFT`**
  - Alert across all interfaces simultaneously → **`PLATFORM_WIDE_SHIFT`**
  - Single interface present → **`SINGLE_PROVIDER_ONLY`**

---

## Multi-Family Model Catalog & Solo-Dev Cost Guide

Any arbitrary OpenRouter model slug works directly via `--models` or `NERF_TRACK_TARGETS`. Built-in presets with reference per-1M pricing include:

| Family | Preset Slugs |
|---|---|
| **Gemini (Default Solo Focus)** | `google/gemini-4-neon` (`$3/$15`), `google/gemini-4-hydrogen` (`$1.50/$7.50`), `google/gemini-helium` (`$1.50/$7.50`), `google/gemini-4-carbon` (`$5/$25`) |
| **Qwen** | `qwen/qwen4-35b-a3b` (`$0.02/$0.15`), `qwen/qwen3.6-35b-a3b` (`$0.12/$0.90`), `qwen/qwen3.8-2.4t-a95b` (`$2/$6`) |
| **Kimi (Moonshot AI)** | `moonshotai/kimi-k3.2-flash` (`$0.30/$1.20`), `moonshotai/kimi-k2.5` (`$0.50/$2.50`), `moonshotai/kimi-k3.1-pro` (`$0.207/$8.10`) |
| **Claude (Anthropic)** | `anthropic/claude-haiku-5.5` (`$0.10/$0.50`), `anthropic/claude-sonnet-4.6` (`$3/$15`), `anthropic/claude-opus-5.5` (`$4/$20`) |
| **ChatGPT (OpenAI)** | `openai/gpt-oss-120b` (`$0.037/$0.17`), `openai/gpt-5.4` (`$2.50/$15`), `openai/gpt-6.1-sol` (`$2/$10`), `openai/gpt-6-astra` (`$10/$50`) |

### Monthly Solo-Dev Cost Estimates
- **Local `agy` Harness Probes (Gemini Ultra) + Existing Railway Hobby Sub:** **`$0/mo` incremental** (`~$3.30/mo` metered inside the `$5/mo` Hobby credit).
- **`solo_lean` 1×/day on OpenRouter (`low` effort, Neon + Hydrogen + Helium):** **`~$3.00–$4.37/mo`** (incl. ~5.5% OpenRouter fee), hard-capped by `NERF_TRACK_MAX_DAILY_USD=0.25`.
- **Moderate daily (`10 probes/day`, 500 in / 1,000 out):** `~$10.44/mo`.

---

## Quickstart & CLI Reference

```bash
# Install & verify
uv sync --extra dev
uv run pytest -v
uv run nerf-track verify-suite

# Run zero-incremental-cost local Antigravity CLI probes
uv run nerf-track run --profile solo_lean --providers agy \
  --agy-models gemini-4-neon-high,gemini-4-neon-xhigh,gemini-4-hydrogen-high,gemini-helium-high

# Run medical safety probes (HealthBench + NOHARM)
uv run nerf-track run --profile medical_lean --providers agy \
  --agy-models gemini-4-neon-high,gemini-4-neon-xhigh

# Run against ANY model family using your own OpenRouter key
export OPENROUTER_API_KEY="sk-or-v1-..."
uv run nerf-track run --profile solo_lean --providers openrouter \
  --models google/gemini-4-neon,qwen/qwen4-35b-a3b,moonshotai/kimi-k3.2-flash,anthropic/claude-sonnet-4.6,openai/gpt-5.4 \
  --effort low --max-daily-usd 0.25

# Inspect drift analysis, generate static HTML/Markdown reports, or run the web app
uv run nerf-track analyze
uv run nerf-track report --out reports/dashboard.html
uv run nerf-track serve --port 8000

# Sync local agy runs to a deployed server (requires NERF_TRACK_INGEST_TOKEN)
uv run nerf-track sync --to https://your-instance.up.railway.app

# Passively sanitize & donate local agy transcript telemetry (NO token, NO private content!)
uv run nerf-track contribute --scan-agy-dir --to https://nerf-track-production.up.railway.app --dry-run

# Print ready-to-use cron & systemd --user templates
uv run nerf-track schedule --print

# Adaptive high-frequency local watcher (~90s Poisson-jittered, shuffled rotation,
# full-jitter exponential backoff on throttling, live agy quota governor, live Railway sync)
uv run nerf-track watch --base-interval 90 --max-backoff 1800 --min-quota 0.20
# Or detached background daemon:
setsid nohup ./scripts/run_local_agy_watch.sh >> data/watch.log 2>&1 < /dev/null &
tail -f data/watch.log
# Stop cleanly:
kill "$(cat data/watch.pid)"
```

---

## Self-Hosting on Railway (Single-Service + Persistent SQLite WAL Volume)

Because Railway Volumes attach safely to one service only, `nerf-track` runs as a **single portable Docker container** (FastAPI + Uvicorn + SQLite WAL + optional in-process scheduler):

```bash
railway init --name nerf-track
railway up --detach --yes
railway volume --service <SERVICE_ID> add --mount-path /data
railway domain --service <SERVICE_ID>
railway variables --service <SERVICE_ID> \
  --set "NERF_TRACK_DATA_DIR=/data" \
  --set "NERF_TRACK_PROFILE=solo_lean" \
  --set "NERF_TRACK_TARGETS=google/gemini-4-neon,google/gemini-4-hydrogen,google/gemini-helium" \
  --set "NERF_TRACK_EFFORT=low" \
  --set "NERF_TRACK_MAX_DAILY_USD=0.25" \
  --set "NERF_TRACK_INGEST_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" \
  --set "NERF_TRACK_ADMIN_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')" \
  --set "OPENROUTER_API_KEY=sk-or-v1-..." \
  --set "NERF_TRACK_SCHEDULER_ENABLED=true"
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | *(empty)* | Enables OpenRouter multi-family scheduled/CLI probing |
| `GEMINI_API_KEY` | *(empty)* | Optional direct Gemini API control arm |
| `NERF_TRACK_PROFILE` | `solo_lean` | Profile for scheduled runs (`solo_lean`, `daily`, `medical_lean`, etc.) |
| `NERF_TRACK_TARGETS` | `google/gemini-4-neon,google/gemini-4-hydrogen,google/gemini-helium` | Comma-separated OpenRouter slugs |
| `NERF_TRACK_EFFORT` | `low` | Reasoning effort (`low`, `medium`, `high`, `xhigh`) |
| `NERF_TRACK_MAX_DAILY_USD` | `0.25` | Hard per-UTC-day API spend cap |
| `NERF_TRACK_SCHEDULE_HOURS` | `24` | In-process scheduler cadence |
| `NERF_TRACK_SCHEDULER_ENABLED` | `false` | Enables background scheduler when API key is present |
| `NERF_TRACK_OPENROUTER_PROVIDER_ORDER` | *(empty)* | Optional provider slug pin (e.g., `google-ai-studio,google-vertex`) |
| `NERF_TRACK_FETCH_GENERATION_DETAILS` | `true` | Queries `/api/v1/generation?id=...` with 404 backoff |
| `NERF_TRACK_INGEST_TOKEN` | *(empty)* | Bearer token required for `POST /api/ingest` |
| `NERF_TRACK_ADMIN_TOKEN` | *(empty)* | Bearer token required for `POST /api/trigger-run` |
| `NERF_TRACK_WEBHOOK_URL` | *(empty)* | Optional webhook notified on `WATCH` / `ALERT_NERF_SUSPECTED` |
| `NERF_TRACK_DATA_DIR` | `./data` | SQLite WAL, JSONL, and daily CSV directory (`/data` on Railway Volume) |

---

## Privacy-First Anonymous Contributions

Anyone on the internet can contribute to **Community Pulse** — **never mixed into automated benchmark alerts**:
- **Strictly stripped before storage** (client-side preview in browser & CLI + enforced server-side): prompts, responses, thinking text, tool arguments, local file paths, emails, API keys (`sk-*`, `AIza*`, `gh*`), Bearer tokens, conversation IDs, and request IDs.
- **Retained fields only:** timestamp, trace format, requested/observed model & provider, token counts (`input`, `output`, `thinking`), `thinking_share`, duration, finish reason, tool-call count, CLI version, and deterministic SHA-256 `dedup_hash`.
- **Zero IP persistence:** rate limiting uses an ephemeral hourly-rotated salted SHA-256 hash in memory.
- Supports 4 trace formats automatically: `agy_transcript` (JSONL), `agy_json`, `openrouter_json`, and `gemini_api_json`.

---

## HTTP API Reference

| Method & Path | Auth | Description |
|---|---|---|
| `GET /health` | Public | Liveness check (`{"ok": true}`) |
| `GET /` | Public | Interactive lay-user dashboard (Days/Weeks/Months/Years + Medical Watch + Community forms) |
| `GET /api/status` | Public | Verdict, probe counts, tracked models, panel hash, spend meter |
| `GET /api/analysis` | Public | Full statistical drift & causal attribution report JSON |
| `GET /api/timeseries?scale=day\|week\|month\|year` | Public | Bucketed pass rates (95% Wilson CI), thinking share, cliff ratio, swap pins |
| `GET /api/medical/summary` | Public | HealthBench axes + NOHARM Completeness/Restraint/Harm-Free/Omission metrics |
| `GET /api/runs` | Public | Recent runs and filtered probe rows |
| `GET /api/catalog` | Public | Multi-family model catalog presets & reference pricing |
| `GET /api/community/summary` | Public | Aggregated anonymous reports & sanitized trace telemetry |
| `POST /api/reports/manual` | Public (rate-limited) | Submit anonymous manual degradation report |
| `POST /api/reports/trace` | Public (rate-limited) | Upload trace for sanitization, deduplication & telemetry storage |
| `POST /api/ingest` | Bearer `NERF_TRACK_INGEST_TOKEN` | Push verified local `agy` runs into the automated timeline |
| `POST /api/trigger-run` | Bearer `NERF_TRACK_ADMIN_TOKEN` | Trigger an immediate background probe batch |

---

## Development & Testing

Built with strict TDD across 6 public seams (observable behavior only, boundary-only mocking, real SQLite WAL in tests):

```bash
uv run pytest -v
```

| Test Module | Seam Covered |
|---|---|
| `tests/test_storage.py` | SQLite WAL, JSONL/CSV exports, spend cap, manual reports, `dedup_hash` |
| `tests/test_suite_integrity.py` | All coding refs & stubs, independent reasoning proofs, LC sizes, refusal flags, panel hashes |
| `tests/test_medical.py` | HealthBench rubrics & axes, NOHARM completeness/restraint/harm, official importers, `/api/medical/summary` |
| `tests/test_providers.py` | OpenRouter reasoning/cost/routing/backoff, `agy` `stream-json` + backend-swap detection, Gemini API |
| `tests/test_stats.py` | Wilson CIs, Miller paired SE, mid-p McNemar, Page-Hinkley, BOCPD, Welch t, Cliff's δ, BH-FDR, attribution |
| `tests/test_community.py` | PII/secret scrubbing, 4-format trace stripping, `low_sample` aggregation, ephemeral rate limiter |
| `tests/test_web_api.py` | All HTTP endpoints, multi-scale `/api/timeseries`, auth guards, spend-cap enforcement |

---

## License & Attribution

Open-source research & monitoring tooling. Please cite upstream benchmarks (**LiveNerf**, **OpenAI HealthBench**, **Stanford ARISE NOHARM**, **Evan Miller `arXiv:2411.00640`**) when referencing their methodologies.
