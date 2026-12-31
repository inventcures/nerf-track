# Domain Glossary — `nerf-track`

Canonical vocabulary used across the specification, tickets, tests, CLI, API, and dashboard.

| Term | Definition |
|---|---|
| **Probe** | A single deterministic, programmatically graded evaluation task (zero LLM-as-a-judge) run against a `(provider, requested_model, effort)` target. Produces both a pass/refusal grade and behavioral telemetry (`thinking_share`, latency, cost, observed backend). |
| **Panel Hash** | Canonical SHA-256 digest (`panel_sha256`) computed over the ordered JSON representation of task IDs, prompts, system prompts, and grader configurations. Cross-window comparisons are only valid across matching panel hashes. |
| **Thinking Share** | Fraction of total output tokens spent on internal chain-of-thought reasoning: `thinking_tokens / total_output_tokens` (where `agy` defines `output_tokens` inclusive of `thinking_tokens`, and Gemini API / OpenRouter normalize total output accordingly). |
| **Backend Swap** | A silent change where `observed_model` (from `agy` `transcript_full.jsonl` `PLANNER_RESPONSE.model`, OpenRouter `response.model`/`provider`, or Gemini API `response.model_version`) diverges from `requested_model` or changes from the established baseline snapshot (e.g., `gemini-4-neon-xhigh` silently served by `gemini-4-neon-s`). |
| **Provider Route Change** | On OpenRouter, a shift in the upstream serving provider slug (e.g., `google-ai-studio` → `google-vertex`) or fallback event captured via `X-OpenRouter-Metadata: enabled` and `GET /api/v1/generation?id=...`. |
| **Thinking Cliff** | Sharp collapse in `thinking_share` when prompt length crosses a context threshold (specifically the `>100k` token `lc_cliff` probe dropping >50% relative to `lc_short`, or >30% relative to baseline `lc_cliff`). |
| **Control Arm** | A secondary model or alternate interface (e.g., `gemini-4-hydrogen-high` or direct API / OpenRouter vs `agy`) run on the same frozen panel to separate harness/product updates from core model weight drift. |
| **Attribution Regime** | Causal classification emitted by `diagnose_divergence`: `HARNESS_OR_ROUTING_DRIFT`, `AGGREGATOR_PROVIDER_DRIFT`, `CORE_MODEL_DRIFT`, `PLATFORM_WIDE_SHIFT`, `NO_DRIFT`, or `SINGLE_PROVIDER_ONLY`. |
| **Solo-Lean Profile** | The default unfunded solo-dev probe profile (`solo_lean`): 6 compact, high-signal probes (1 per functional axis) run once per day at `reasoning.effort="low"` across Gemini Neon, Hydrogen, and Helium (~$3–$4.40/mo on OpenRouter). |
| **Daily Spend Cap** | Hard per-UTC-day cost ceiling (`NERF_TRACK_MAX_DAILY_USD`, default `$0.25/day`) enforced before executing paid API probes; returns `SPEND_CAP_REACHED` without calling upstream APIs once reached. |
| **Manual Report** | An anonymous, rate-limited community submission reporting perceived model behavior using structured symptom tags (e.g., `thinking_drop`, `backend_swap`, `working_normally`), severity (1–5), and PII-scrubbed notes. Strictly segregated from automated benchmark alerts. |
| **Sanitized Trace** | An anonymous telemetry submission parsed from `agy` JSONL transcripts, `agy --output-format json`, OpenRouter responses, or Gemini API responses after **dropping all prompts, responses, thinking text, tool arguments, local file paths, credentials, and user/conversation identifiers**. Deduplicated by a deterministic SHA-256 `dedup_hash`. |
