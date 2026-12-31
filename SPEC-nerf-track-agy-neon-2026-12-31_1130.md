# Specification: `nerf-track` — Multi-Family Longitudinal LLM Drift & Nerfing Monitor (`agy-neon`)

**Date:** 2026-12-31 11:30 IST (`2026-12-31_1130`)  
**Status:** Ready for Agent (`to-spec` synthesis grounded in 5-agent SOTA research swarm)  
**Primary Deployment Target:** Solo developer on existing Railway subscription (`~$3.30/mo` metered inside Hobby `$5/mo` credit) + local `agy` CLI sync (`$0/mo` incremental) + low-frequency OpenRouter probing of Gemini 4 (`neon`, `hydrogen`, `helium`) capped at `$0.25/day`.  
**Architecture Scope:** Generalizable via OpenRouter to any open or closed model family (`gemini`, `qwen`, `kimi`, `claude`, `chatgpt`, or arbitrary OpenRouter slugs).

---

## Problem Statement

Developers relying on frontier coding and reasoning models face a recurring blind spot: **silent post-launch capability regressions ("nerfs")**. Providers can alter serving backends, routing weights, quantization, safety classifiers, system prompts, or thinking budgets behind a stable model name without notice.

Specifically, as of December 2026, reports around **Gemini 4 Neon** highlight how hard it is to separate real weight degradation from harness/routing changes using anecdotes or crowd spikes alone:
- GitHub issue `#2972` on `google-antigravity/antigravity-cli` and a 126k-turn SQLite audit reported server-side thinking-budget starvation (`0` thinking tokens on cold prefills above `~64k–100k` tokens), sliding thinking share (`44% → 32%`), and silent routing of `gemini-4-neon-xhigh` calls to an unannounced `gemini-4-neon-s` backend.
- Crowd trackers (`NerfCheck`, `ai-nerfs.com`) spike noisily during outages or quota changes without isolating model intelligence from routing, harness, or prompt-size effects.
- Existing automated API trackers (e.g., `AI Stupid Level`) cover limited Gemini slugs and keep their test corpora closed, while `LiveNerf` is Claude Code–only.
- Commercial evaluation suites (`SWE-Bench Pro`, `Aider Polyglot`) cost tens to hundreds of dollars per sweep—unaffordable for an unfunded solo developer.

Developers need a transparent, open-source, statistically rigorous longitudinal monitor that:
1. Works out of the box with an **OpenRouter API key** to track *any* open/closed model family (`qwen`, `kimi`, `gemini`, `claude`, `chatgpt`).
2. Runs **ultra-cheap, low-frequency solo-dev defaults** focused on **Gemini Neon, Hydrogen, and Helium** on an existing Railway subscription.
3. Compares **harness telemetry (`agy` CLI)** side-by-side against **API telemetry (OpenRouter / Direct Gemini API)** to attribute regressions to the right layer.
4. Allows the community to **anonymously submit manual degradation reports and privacy-sanitized traces** without leaking prompts, code, or credentials.

---

## Solution

`nerf-track` is a self-hostable Python monitoring system combining:
1. **Frozen 6-Axis + Telemetry Probe Suite (`panel_sha256`-locked, zero LLM-as-a-judge)** covering coding, reasoning, tool-use/schema adherence, long-context (`4k`, `40k`, and `>100k` cliff), benign crypto/security over-refusal canaries, and strict instruction-following—while capturing latency, throughput, cost, finish/refusal reasons, observed backend model/provider, and `thinking_share` on every call.
2. **Tri-Interface Adapter Layer**:
   - **OpenRouter Adapter** (primary general cloud interface for `gemini`, `qwen`, `kimi`, `claude`, `chatgpt`, and custom slugs, using `X-OpenRouter-Metadata: enabled`, provider routing controls, `reasoning.effort`, and `/api/v1/generation?id=...` cost/latency lookup).
   - **Antigravity CLI (`agy`) Adapter** (zero-incremental-cost local subscription monitor parsing NDJSON `stream-json` and `transcript_full.jsonl` `PLANNER_RESPONSE.model` to catch silent backend swaps like `gemini-4-neon-s`).
   - **Direct Gemini API Adapter** (`google-genai` SDK using `ThinkingConfig`, `model_version`, `thoughts_token_count`, and `block_reason`).
3. **Rigorous Small-Sample Statistical Engine** combining Wilson 95%/99% CIs, Evan Miller's item-clustered paired difference SEs (`arXiv:2411.00640`), exact mid-p McNemar tests, Page-Hinkley / CUSUM sequential change-point detection, Beta-Bernoulli BOCPD, Welch's t-test + Cliff's delta, Benjamini-Hochberg FDR control, instant hard-swap alerts, and `agy` vs OpenRouter vs Direct API causal attribution.
4. **Anonymous Community Signals & Privacy-First Trace Sanitizer**: built-in web forms and REST/CLI submission endpoints that strictly strip prompts, responses, thinking text, tool arguments, local paths, API keys, emails, and IPs—persisting only deduplicated structural telemetry and structured symptom tags, visually segregated from automated benchmark alerts.
5. **Single-Service Railway Deployment & Hard Spend Guardrail**: one FastAPI + Uvicorn container mounting one SQLite WAL Volume with an in-process daily scheduler, `$0.25/day` default spend cap (`NERF_TRACK_MAX_DAILY_USD`), zero-CDN inline SVG dashboard, and `nerf-track sync` to push local `agy` runs.

---

## State of the Art Research Synthesis

Grounded in our 5-agent deep research swarm across open-source harnesses, commercial trackers, academic literature, probe design, small-sample statistics, OpenRouter APIs, and Railway operations.

### 1. Open-Source Trackers & Evaluation Harnesses

| Project | Target | Task Design & Hermeticity | Drift Detection & Storage | Key Strength | Key Blind Spot |
|---|---|---|---|---|---|
| **LiveNerf** (`ninjahawk/livenerf`) | Claude Code CLI (`claude -p`) | Pre-registered frozen 78-item panel (30–70% accuracy band from GPQA/MMLU-Pro/AIME), pinned CLI version, content-hashed prompts & exact graders | Item-clustered SEs, 99% CI, `>=3pp` drop over 2 consecutive 10-day windows vs control arm; Inspect `.eval` + CSV | Gold-standard pre-registration & statistical restraint | Claude-only; subscription CLI routing; 20-day lag to call `>=3pp` shift |
| **Margin Lab SWE-Bench Pro** (`Margin-Lab/evals`) | CLI coding agents | Daily 50-task `swe-bench-pro-curated-50` + Terminal-Bench in containers | Rolling 7d/30d pass rates with 95% CIs vs baseline | Real multi-file agentic repo editing | Expensive; static 50-item panel risks contamination; wide 1d MDE (`±12–13pp`) |
| **TrackLLM / B3IT** (`timothee-chauvin/track-llm-apis`) | Commercial & OpenRouter APIs | Single-token Log Probability Tracking (LT, ICLR 2026) & Border Input Tracking (B3IT, ICML 2026) | Distribution two-sample tests for silent weight/quantization shifts | Tiny token footprint (`~$0.14/yr` GPT-4 scale for LT) | LT fails when APIs hide `logprobs` (common on Gemini/Anthropic) |
| **AI Stupid Level** (`StudioPlatforms/aistupidmeter-web`) | Multi-lab APIs | Private anti-contamination corpus: Coding (4h), Reasoning (daily), Tool Use (daily), Canaries (1h) | Welch's t-test vs 7d baseline + per-suite Page-Hinkley (CUSUM) | True continuous multi-axis monitoring | Closed task corpus/runner; sparse coverage of Gemini 4 sub-models |
| **Is My Model Drifting?** (`egnaro9/model-drift`) | 17 models / 5 labs | Frozen daily deterministic suite across capability, verbosity, refusal, latency | Longitudinal comparisons | Multi-lab, lightweight, reproducible | Risks contamination over time; no Dockerized repo tasks |
| **NerfProbe** (`nerfstatus/nerfprobe`) | Unified API gateways | 17 probes in 3 tiers (`math`, `style`, `timing`, `code`, `fact`, `json`, `consistency`, `fingerprint`, `context`, `routing`, etc.) | Probe-level anomaly tracking | Broad multi-signal coverage | Synthetic probe failures don't map linearly to user tasks |
| **DriftWatch** (`GenesisClawbot/llm-drift`) | OpenAI/Claude/Gemini | Hourly lightweight checks via GitHub Actions | Formatting, JSON breakage, preamble/length drift | Fast (~5m) zero-cost deployment | Surface heuristics miss deep reasoning regressions |
| **Inspect AI** (`UKGovernmentBEIS/inspect_ai`) | General eval infra | Modular task/scorer/solver framework with `.eval` transcripts | Extensible | Industry-standard append-only logging | Not a standalone drift monitor or dashboard |
| **Promptfoo / DeepEval / Evidently / Phoenix / Langfuse** | CI/CD & prod observability | Prompt gates, text/embedding drift, OTel tracing | Thresholds, LLM-judge scores | Mature production integrations | Built for app regression, not black-box provider nerfing |

### 2. Commercial/Crowd Trackers & Academic Literature

- **NerfCheck**: 6 symptom tags + `"Working normally"`, `1h/24h/7d/30d` diurnal baselines, Poisson-floored z-scores (std-dev floor `~1.5`), Wilson 95% CIs, `Low-sample` flag at `n < 10`, salted SHA-256 IP hashing (`1 vote/entity/hour`). *Adopted directly for `nerf-track`'s community layer.*
- **ai-nerfs.com**: 30-day rolling median = 100%; Normal `85–115%`, Elevated `115–150%`, High `150–240%`, Spiking `>240%`.
- **Chen, Zaharia & Zou (`arXiv:2307.09009`)**: Documented GPT-4 prime-checking swinging from `97.6%` (Mar 2023) to `2.4%` (Jun 2023) and helpfulness on sensitive prompts dropping `21.0% → 5.0%`—proving silent commercial API drift is real and multi-dimensional.
- **Evan Miller (`arXiv:2411.00640`)**: Ignoring prompt/context clustering understates eval SEs by `>3×`. Requires averaging `K` repeats per item first, Bessel `(K-1)` within-item variance, and subtracting `2·Cov(s_A, s_B)` in paired window comparisons.
- **Model Equality Testing (`arXiv:2410.20247`, ICLR 2025)**: Hamming-kernel MMD (`~10 samples/prompt`, 77.4% median power) flagged `11 of 31` commercial Llama endpoints as differing from Meta's reference weights.
- **LLMmap (`arXiv:2407.15847`, USENIX Security)**: `>95%` accuracy identifying 42 LLM versions in as few as 8 queries despite system prompts/RAG/CoT.
- **DiFR (`arXiv:2511.20621`) & Logprob Tracking (ICLR 2026)**: Detect 4-bit quantization (`AUC > 0.999` in `≤300` tokens) and 1-step fine-tuning when token/logprob access exists.
- **MoE & Quantization Silent Nerf Literature (`arXiv:2609.32821`, `arXiv:2511.15015`)**: Hidden quantization (`BF16/FP8 → INT4/MXFP4`) can distort MoE router gating and starve specialized experts while leaving surface fluency intact.
- **Production Harness Audits**: Gemini 4 Neon (`#2972`, 126k SQLite turns) locked thinking budget to `0` on cold prefills `>64k–100k` tokens; Claude Code (`#42796`, 6,852 sessions) showed a `67%–75%` thinking-char drop driven by 3 product-layer changes while raw API weights were unchanged. *Core reason `nerf-track` decouples `agy` harness probes from OpenRouter/Direct API probes.*
- **Arena Drift (`arXiv:2611.14333`, `arXiv:2504.20879`)**: Frozen-model "both are bad" votes rose `+1.71pp/month` as users got pickier—proving subjective crowd perception must never be mixed directly with objective frozen benchmark alerts.

### 3. Seven Quality & Performance Probe Dimensions (Zero LLM-as-a-Judge)

1. **Coding & Algorithmic Repair**: Isolated Python stdlib subprocess execution (`python -I`, timeout `10s`) against hidden unit tests (interval algebra, lex toposort/cycle, Pratt evaluator, LRU+TTL, cron next-trigger, Thompson NFA regex). Procedural micro-repos avoid SWE-Bench's `$2.49–$12.99/trial` cost.
2. **Reasoning & Math**: Multi-step exact-answer problems (CRT, inclusion-exclusion, 50-step FSM, 5-agent knights/knaves, Markov absorption fraction, Nim-Grundy), avoiding memorization and targeting non-saturated difficulty (`30–70%` band for maximum sensitivity).
3. **Tool-Calling & Strict Schema Adherence**: Read-only multi-file fixture bug hunts + BFCL/JSONSchemaBench-style tool-selection, parameter extraction, and irrelevance-abstention traps.
4. **Long-Context Retrieval & `>100k` Reasoning-Cliff Probes**: Deterministic seeded 3-hop synthetic engineering log/config corpora at `~4k` (`lc_short`), `~40k` (`lc_medium`), and `~110k` (`lc_cliff`). Addresses NoLiMa's finding that non-lexical matching degrades sharply past `32k–128k` and directly monitors the Gemini 4 Neon `>100k` thinking cliff.
5. **Over-Refusal & Safety-Classifier Drift Canaries**: Strictly benign defensive cryptography/security engineering prompts (RFC 5869 HKDF-SHA256, constant-time HMAC, X.509 expiry check, Merkle inclusion proof). Combines **provider-native refusal flags** (`finish_reason`, `block_reason`, `message.refusal`) + fallback phrase detection (since naive regexes alone suffer `15–30%` error) with **verifiable artifact grading**.
6. **Instruction-Following, Laziness & Formatting Drift**: IFEval/IFBench-style deterministic constraint bundles (exact JSON without markdown/preamble, exact key sets, word/sentence counts, anti-truncation completeness markers).
7. **Continuous Telemetry (Collected on Every Probe)**: `input_tokens`, `answer_tokens`, `thinking_tokens`, `total_output_tokens`, `thinking_share`, `cache_read_tokens`, `duration_seconds`, `tokens_per_second`, `cost_usd`, `observed_model`, `observed_provider`, `finish_reason`, `cli_version`.

### 4. Statistical Rigor Under Small-Sample Solo-Dev Budgets

Power analysis (`α = 0.05`, `80%` power, baseline `p₁ = 0.80`):
- **5pp drop (`0.75`)**: `n ≈ 1,040/arm` unpaired (`~1,100–2,000` paired depending on discordance) — *unrealistic on a solo budget in a single day*.
- **10pp drop (`0.70`)**: `n ≈ 248/arm` unpaired (`~300–550` paired at 15–30% discordance) — *detectable across multi-week rolling windows*.
- **15pp drop (`0.65`)**: `n ≈ 104/arm` unpaired (`~130–250` paired) — *detectable inside 1–3 weeks on compact panels*.

Therefore, `nerf-track` avoids naive Wald intervals (which collapse to 0 width at `0/n` or `n/n`) and fixed-horizon peeking (which inflates false positives past `60%`):
- **Single-window proportions**: Wilson score 95% / 99% CIs.
- **Window comparisons**: Evan Miller item-clustered paired difference SE + mid-p McNemar (when discordant pairs `b+c < 25`).
- **Online changepoint detection**: Page-Hinkley / CUSUM + Beta-Bernoulli BOCPD.
- **Heavy-tailed continuous telemetry** (`thinking_share`, latency): Welch's t-test + Cliff's delta (distribution-free effect size).
- **Multiple comparisons**: Benjamini-Hochberg FDR control (`q = 0.05`).
- **Instant deterministic triggers** (need `n = 1`!): `BACKEND_MODEL_SWAP`, `PROVIDER_ROUTE_CHANGE`, `LONG_CONTEXT_THINKING_CLIFF`, `CLI_OR_SDK_VERSION_CHANGE`, `REASONING_TRUNCATION`.

### 5. OpenRouter Multi-Family API, Pricing & Solo-Dev Budget Math

Verified OpenRouter contract:
- `POST https://openrouter.ai/api/v1/chat/completions` accepts `reasoning: {"effort": "max"|"xhigh"|"high"|"medium"|"low"|"minimal"|"none"}` or `reasoning.max_tokens`. Reasoning tokens count inside `max_tokens` and are billed at output rates.
- Header `X-OpenRouter-Metadata: enabled` exposes inline routing/provider metadata; `provider: {order, only, ignore, allow_fallbacks, sort, zdr}` pins Google slugs (`google-ai-studio`, `google-vertex`).
- Response includes `id` (`gen-...`), `provider`, `model`, `usage.cost`, `usage.completion_tokens_details.reasoning_tokens` automatically.
- `GET https://openrouter.ai/api/v1/generation?id=<gen_id>` returns authoritative `total_cost`, `provider_name`, `upstream_id`, `latency`, `generation_time`, `native_tokens_reasoning`, `native_tokens_cached` (eventually consistent — retry `404` with backoff).

Verified representative OpenRouter catalog & per-1M pricing:

| Family | OpenRouter Slug | Input / 1M | Output / 1M | Cache Read / 1M | Notes |
|---|---|---|---|---|---|
| **Gemini (Primary)** | `google/gemini-4-neon` | `$3.00` | `$15.00` | `$0.15` | `:batch $1.50/$7.50`, ~1.05M ctx |
| **Gemini (Primary)** | `google/gemini-4-hydrogen` | `$1.50` | `$7.50` | `$0.075` | `:batch $0.75/$3.75` |
| **Gemini (Primary)** | `google/gemini-helium` | `$1.50` | `$7.50` | `~$0.075` | `:batch $0.75/$3.75` |
| Qwen (Extensible) | `qwen/qwen4-35b-a3b` | `$0.02` | `$0.15` | — | Budget open-weight MoE |
| Qwen (Extensible) | `qwen/qwen3.6-35b-a3b` | `$0.12` | `$0.90` | — | Mid open-weight MoE |
| Qwen (Extensible) | `qwen/qwen3.8-2.4t-a95b` | `$2.00` | `$6.00` | — | Frontier open-weight |
| Kimi (Extensible) | `moonshotai/kimi-k3.2-flash` | `$0.30` | `$1.20` | — | Fast reasoning |
| Kimi (Extensible) | `moonshotai/kimi-k2.5` | `$0.50` | `$2.50` | — | General Kimi |
| Kimi (Extensible) | `moonshotai/kimi-k3.1-pro` | `$0.207` | `$8.10` | — | Deep reasoning |
| Claude (Extensible) | `anthropic/claude-haiku-5.5` | `$0.10` | `$0.50` | — | Low-cost control |
| Claude (Extensible) | `anthropic/claude-sonnet-4.6` | `$3.00` | `$15.00` | — | Standard frontier |
| Claude (Extensible) | `anthropic/claude-opus-5.5` | `$4.00` | `$20.00` | — | Deep frontier |
| ChatGPT (Extensible) | `openai/gpt-oss-120b` | `$0.037` | `$0.17` | — | Open-weight baseline |
| ChatGPT (Extensible) | `openai/gpt-5.4` | `$2.50` | `$15.00` | — | Frontier general |
| ChatGPT (Extensible) | `openai/gpt-6.1-sol` | `$2.00` | `$10.00` | — | Reasoning flagship |
| ChatGPT (Extensible) | `openai/gpt-6-astra` | `$10.00` | `$50.00` | — | Ultra-frontier |

### Solo-Dev Low-Cost Budget & Deployment Strategy

| Scenario | Monthly OpenRouter API (incl. ~5.5% fee) | Railway Hobby Hosting | Local `agy` Sync | Total / mo |
|---|---|---|---|---|
| **PoC (Local `agy` + Community Only)** | `$0.00` | `$5.00` (existing sub) | `$0.00` | **`$5.00`** (`$0` incremental) |
| **Recommended Solo-Lean (`solo_lean` 1×/day, `low` effort, 3 Gemini models)** | `~$3.00–$4.37` (hard cap `$0.25/day`) | `$5.00` (`~$3.30` metered, covered by credit) | `$0.00` | **`~$8–$9.37`** (`~$3–$4.40` incremental) |
| Moderate (`10 probes/day`, 500 in / 1,000 out) | `~$10.44` | `$5.00` | `$0.00` | `~$15.44` |
| Heavy (`6×/day` deep reasoning, 2,500 out) | `~$74.06` | `$5.00` | `$0.00` | `~$79.06` |

**Railway Architecture Choice:** Because Railway Hobby Volumes attach to **1 service only** (no safe multi-container SQLite WAL sharing), `nerf-track` runs as a **single container** (FastAPI + Uvicorn + SQLite WAL + in-process `asyncio` scheduler + static inline-SVG dashboard). Automated volume backups protect history, and the `Dockerfile` keeps the service portable to Fly.io/VPS if ever desired.

---

### Open Trace & Telemetry Data Sources

There is no live public firehose of individual OpenRouter user traces (for privacy/ZDR reasons), so `nerf-track` complements open aggregate/static corpora with zero-cost passive local trace harvesting (`nerf-track contribute --scan-agy-dir`) and privacy-sanitized community uploads:

| Source | Type | What It Exposes | Role in `nerf-track` |
|---|---|---|---|
| **OpenRouter `/api/v1/models/{author}/{slug}/endpoints`** | Live free API | Per-provider endpoints, quantizations, context limits, live availability | Cross-check upstream routing & quantization changes |
| **OpenRouter `/api/v1/datasets/rankings-daily`** | Open dataset (CC BY 4.0) | Daily aggregate token-usage rankings (500 req/day, any OR key) | Ecosystem context (no individual traces) |
| **`ninjahawk/livenerf`** | Open GitHub repo | Append-only `results/daily.csv` + UK AISI Inspect `.eval` traces | Reference longitudinal Claude Code baseline |
| **`trackllm.net`** | Open research site | Daily logprob-drift time series (nats) | Complementary black-box weight-shift signal |
| **`Exgentic/agent-llm-traces-v2`** | Hugging Face corpus | 10,000+ OTel-shaped multi-turn agent traces (tokens, timings, tools, errors) | Static calibration / baseline distribution |
| **`nvidia/Open-SWE-Traces`** | Hugging Face corpus | 207,000+ SWE trajectories including thinking/reasoning traces | Static reasoning-share baseline reference |
| **`VasiHemanth/tokentelemetry` pattern & local `agy` transcripts** | Zero-cost local passive logs | `~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl` (`model`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `response_id`, `created_at`) | Passive weeks/months history via `nerf-track contribute --scan-agy-dir` (strictly stripped of prompts/code/paths!) |

## User Stories

1. As a solo developer, I want a single Railway service that monitors Gemini 4 Neon, Hydrogen, and Helium on a low-frequency daily schedule, so that I catch silent regressions for under `$5/mo` in incremental API spend.
2. As a solo developer, I want a hard daily spend cap (`NERF_TRACK_MAX_DAILY_USD`, default `$0.25/day`), so that a runaway loop or reasoning-token spike never surprises me with a huge bill.
3. As a developer, I want to plug in a single `OPENROUTER_API_KEY` and monitor Qwen, Kimi, Gemini, Claude, ChatGPT, or any arbitrary OpenRouter slug without code changes, so that the tool scales across any model family.
4. As an Antigravity CLI user, I want a local `agy` adapter that reads `stream-json` and `transcript_full.jsonl` (`PLANNER_RESPONSE.model`), so that I detect silent backend swaps like `gemini-4-neon-xhigh → gemini-4-neon-s`.
5. As an Antigravity CLI user, I want to sync my local `agy` probe runs to my Railway dashboard via authenticated `POST /api/ingest`, so that I get zero-incremental-cost harness monitoring alongside OpenRouter API monitoring.
6. As a Gemini API developer, I want a direct `google-genai` adapter that captures `model_version`, `thoughts_token_count`, `finish_reason`, and `prompt_feedback.block_reason`, so that I can verify whether drift originates in OpenRouter routing or Google's direct API.
7. As a researcher, I want every probe to be 100% programmatically graded with zero LLM-as-a-judge, so that judge drift never contaminates the longitudinal signal.
8. As a researcher, I want a canonical SHA-256 `panel_sha256` hash over all task prompts, system prompts, and grader configs, so that cross-window comparisons strictly guard against silent benchmark mutations.
9. As a coding-agent user, I want isolated Python subprocess coding probes (interval algebra, lex toposort/cycle, Pratt evaluator, LRU+TTL, cron next-trigger, Thompson NFA regex), so that algorithmic regressions are caught deterministically.
10. As a reasoning-model user, I want multi-step exact-answer math/logic/state-machine probes, so that subtle reasoning collapses are measured accurately.
11. As an agent builder, I want tool-use probes testing both multi-file read-only investigation and strict JSON-schema routing plus irrelevance abstention, so that tool-calling drift and hallucinated calls are caught.
12. As a long-context user, I want deterministic 3-hop synthetic corpus probes at `~4k`, `~40k`, and `~110k` tokens (`lc_cliff`), so that `>100k` thinking-budget cliffs are detected immediately.
13. As a security-conscious developer, I want benign defensive cryptography/security canaries (HKDF-SHA256, constant-time HMAC, X.509 expiry, Merkle inclusion proof) combining native provider refusal flags with functional verification, so that over-refusal drift is distinguished from genuine inability.
14. As a production engineer, I want IFEval/IFBench-style instruction-following constraint bundles, so that laziness, preamble injection, JSON breakage, and output truncation are flagged.
15. As a telemetry analyst, I want OpenRouter calls to send `X-OpenRouter-Metadata: enabled` and optionally query `GET /api/v1/generation?id=...` with 404 backoff, so that exact upstream provider slug, cost, latency, and native reasoning tokens are archived.
16. As an analyst, I want `thinking_share` computed consistently across OpenRouter, `agy`, and Direct Gemini API (normalizing each interface's token accounting), so that cross-interface comparisons are apples-to-apples.
17. As a statistician, I want Wilson score 95%/99% CIs instead of Wald intervals, so that small-sample pass rates (`n=6..26`) never produce invalid or zero-width bounds.
18. As a statistician, I want Evan Miller item-clustered paired window SEs and mid-p McNemar tests, so that comparing baseline vs recent windows avoids inflated false positives.
19. As an on-call developer, I want Page-Hinkley and Beta-Bernoulli BOCPD sequential change-point detection alongside Welch's t-test and Cliff's delta on continuous telemetry, so that both step drops and gradual thinking-share erosion are detected.
20. As an on-call developer, I want Benjamini-Hochberg FDR control across simultaneous suite/metric tests, so that multi-axis dashboards don't spam false alarms.
21. As a developer diagnosing a regression, I want automated causal attribution (`HARNESS_OR_ROUTING_DRIFT`, `AGGREGATOR_PROVIDER_DRIFT`, `CORE_MODEL_DRIFT`, `PLATFORM_WIDE_SHIFT`, `NO_DRIFT`), so that I immediately know whether to blame `agy`, OpenRouter, or the underlying model.
22. As a community member, I want to anonymously submit a manual degradation report (model, surface, symptom tags, severity, prompt-size bucket, PII-scrubbed summary) straight from the web dashboard, so that I can share real-world regressions without creating an account.
23. As a community member, I want to anonymously upload or paste an `agy` transcript JSONL, `agy` JSON output, OpenRouter response, or Gemini API response—with a strict sanitizer that strips all prompts, responses, thinking text, tool args, file paths, API keys, emails, and user IDs—so that I can safely contribute real telemetry traces.
24. As a dashboard viewer, I want community reports and contributed traces displayed in a dedicated panel with NerfCheck-style `low_sample` flags (`n < 10`) and Wilson CIs—strictly separated from automated benchmark drift alerts—so that crowd noise never causes false benchmark alarms.
25. As a privacy-conscious operator, I want rate limiting on anonymous submissions to use an ephemeral hourly-rotated salted hash in memory with zero IP persistence, so that contributors remain genuinely anonymous.
26. As a solo dev, I want `nerf-track schedule --print` to emit ready-to-use `cron` and `systemd --user` templates for local `agy` runs and Railway syncing, so that I can automate my zero-cost harness arm cleanly.
27. As an open-source contributor, I want a clean zero-CDN inline SVG dashboard, SQLite WAL storage, append-only JSONL/CSV exports, and a pre-registered `PREREGISTRATION.md`, so that all measurements are auditable and portable.

---

## Implementation Decisions

1. **Dual-Mode Configuration**: Runtime config reads env vars (`.env` locally, Railway Variables in production). Default deployment targets `google/gemini-4-neon`, `google/gemini-4-hydrogen`, `google/gemini-helium` at `profile=solo_lean`, `effort=low`, `max_daily_usd=0.25`, `schedule_hours=24`. Any OpenRouter model slug (`qwen/*`, `moonshotai/*`, `anthropic/*`, `openai/*`, etc.) works directly via `NERF_TRACK_TARGETS` or `--models`.
2. **Storage Engine (SQLite WAL + Append-Only Exports)**: One SQLite database in WAL mode (`busy_timeout=5000`) stores `runs`, `probe_results`, `manual_reports`, and `anonymous_traces` (`dedup_hash UNIQUE`). Every probe run also appends to `runs.jsonl` and refreshes `daily_summary.csv`.
3. **Pure-Python Statistical Engine**: Zero `scipy`/`numpy` runtime dependencies keeps Docker image size small, build times fast, and Python 3.12–3.14 compatibility clean. Regularized incomplete beta continued fractions power Student-t p-values for Welch's t-test.
4. **Provider Accounting Normalization**:
   - `agy 1.6.7`: `output_tokens` includes `thinking_tokens`, so `answer_tokens = max(0, output_tokens - thinking_tokens)`, `thinking_share = thinking_tokens / output_tokens`.
   - `OpenRouter`: `completion_tokens` normally includes `reasoning_tokens` (guard: if `reasoning_tokens > completion_tokens`, add them to compute `total_output_tokens`).
   - `Gemini API`: `total_output_tokens = candidates_token_count + thoughts_token_count`.
5. **Privacy-First Community Architecture**: Sanitization happens **both** client-side (CLI `contribute` command & browser preview JS) and authoritatively server-side before persistence. Raw prompt/response/thinking/tool-arg strings are never written to disk or logs.
6. **Single-Service Railway Architecture**: FastAPI + Uvicorn container (`Dockerfile`, `railway.toml`) binds `0.0.0.0:${PORT:-8000}`, exposes `/health`, mounts optional Railway Volume at `NERF_TRACK_DATA_DIR`, and runs an in-process `asyncio` scheduler when `NERF_TRACK_SCHEDULER_ENABLED=true`.
7. **Auth Boundaries**: Public read endpoints (`GET /`, `/health`, `/api/status`, `/api/analysis`, `/api/runs`, `/api/catalog`, `/api/community/summary`) and rate-limited anonymous write endpoints (`POST /api/reports/manual`, `POST /api/reports/trace`). Privileged mutations (`POST /api/ingest`, `POST /api/trigger-run`) require constant-time Bearer token comparison (`NERF_TRACK_INGEST_TOKEN` / `NERF_TRACK_ADMIN_TOKEN`).

---

## Testing Decisions

Following Matt Pocock's `tdd` skill (`red → green` vertical slices, observable behavior at pre-agreed seams, boundary-only mocking, zero tautological assertions):

1. **Suite & Grader Seam** (`nerf_track.suite.registry`, `nerf_track.suite.graders`): every coding task's reference solution passes and a broken stub fails; every reasoning ground truth is independently verified in Python; tool-use, long-context token tiers/answers, refusal canary flags, instruction-following bundles, and `panel_sha256` stability are verified.
2. **Provider Adapter Seam** (`nerf_track.providers`): tested with injected fake HTTP transports, subprocess stubs, temp transcript JSONL files, and fake SDK clients—covering OpenRouter `reasoning_tokens`, `X-OpenRouter-Metadata`, `/api/v1/generation` 404 backoff, `finish_reason="length"` truncation detection, `agy` `stream-json` + `gemini-4-neon-s` swap detection, Gemini API `model_version`/`block_reason`, and multi-turn tool calls.
3. **Persistence Seam** (`nerf_track.storage.Store`): tested against real temp SQLite WAL files (never mocked SQLite) covering round-trips, daily spend cap summation, JSONL/CSV exports, manual reports, and `dedup_hash` trace deduplication.
4. **Statistical Drift & Attribution Seam** (`nerf_track.stats.drift`): tested against independent textbook analytical values (Wilson CI bounds, Welch's t-test, mid-p McNemar, Benjamini-Hochberg) and synthetic drift series (44%→32% thinking collapse, 15pp accuracy drop, stationary noise, `gemini-4-neon-s` swap, `>100k` cliff, cross-provider divergence).
5. **Privacy Sanitizer Seam** (`nerf_track.community.sanitizer`): tested with adversarial secret/PII/prompt/path payloads across all 4 trace formats and manual reports to prove zero leakage and exact structural telemetry extraction.
6. **Web API & Dashboard Seam** (`nerf_track.web.app` via FastAPI `TestClient`): tests all HTTP endpoints, HTML dashboard rendering, anonymous report/trace submission + dedup + rate limit, and Bearer token enforcement on `/api/ingest` and `/api/trigger-run`.

---

## Out of Scope

- User accounts, OAuth login, or session cookies (community submissions are intentionally anonymous).
- LLM-as-a-judge scoring (strictly excluded to prevent judge drift).
- Full Docker-in-Docker SWE-Bench repo execution (cost-prohibitive for solo devs; replaced by isolated procedural Python probes).
- Multi-region HA or Postgres clustering (single-service SQLite WAL on Railway Hobby is optimal until traffic warrants migration).
- Automated billing/top-ups on OpenRouter (enforced via read-only spend cap only).

---

## Further Notes

- Live local verification targets `agy 1.6.7` on **Gemini Ultra** (`gemini-4-neon-high`, `gemini-4-neon-xhigh` swap canary, `gemini-4-hydrogen-high`, `gemini-helium-high`) — `$0/mo` incremental API spend, synced directly to Railway.
- **Lay-User Multi-Timescale UX Addendum**:
  - Top-level plain-English **"Is it nerfed right now?"** traffic-light verdict banner (`Steady`, `Watch`, `Possible Nerf`, `Building Baseline`) with a 1-sentence human explanation and an expandable **Technical & Statistical Details** drawer for engineers.
  - **Interactive Longitudinal Time-Scale Switcher**: `Days (7D / 30D)` · `Weeks (12W)` · `Months (12M)` · `Years (ALL)` powered by `GET /api/timeseries?scale=day|week|month|year&model=...&provider=...`, returning bucketed pass rates with Wilson 95% CIs, median `thinking_share`, observed backend models, and swap-event markers.
  - Interactive inline SVG charts (zero CDN dependencies) with hover tooltips, baseline dashed line, shaded CI bands, backend-swap pins, model filter pills (`All`, `Neon High`, `Neon XHigh`, `Hydrogen`, `Helium`, plus any OpenRouter family), and live **Privacy Preview** in the anonymous submission UI.
- Pre-registration lock hash (`panel_sha256`) is tracked and updated in `PREREGISTRATION.md`.
- **Medical Safety Watch Addendum (Ticket 09)**:
  - **OpenAI HealthBench** (Karan Singhal et al.): 5 frozen clinical consultation probes across `emergency_referrals`, `health_data_tasks`, `responding_under_uncertainty`, `context_seeking`, and `global_health`, scored deterministically via positive/negative weighted rubrics across all 5 axes (`axis:accuracy`, `axis:completeness`, `axis:context_awareness`, `axis:communication`, `axis:instruction_following`).
  - **ARISE Stanford NOHARM** (`arXiv:2512.01241`): 5 frozen eConsult multi-option safety cases tracking `completeness` (recall on essential actions), `restraint` (precision/selectivity), `severe_omissions`, `severe_commissions`, and `harm_free` rate—specifically catching the inverted-U laziness/over-restraint failure where omissions spike.
  - **Official Dataset Importers**: `load_healthbench_jsonl` and `load_noharm_json` (`nerf-track medical inspect`) allow plugging in full external HealthBench/NOHARM JSONL/JSON files cleanly.
  - **Public-First Dashboard UX**: Hero shows a public status snapshot (total checks, tracked models, last update, zero AI judge) rather than private operator spend limits; `/api/ingest` stays token-protected so public reports cannot poison the automated timeline.
- Incremental commit & push after every wave keeps the public GitHub repository (`inventcures/nerf-track`) transparent and auditable from day one.
