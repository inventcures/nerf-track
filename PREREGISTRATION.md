# Pre-Registration (`PREREGISTRATION.md`)

Inspired by `ninjahawk/livenerf`'s pre-registration discipline, this file records the measurement rules **before** longitudinal data collection begins so post-hoc threshold tuning cannot manufacture false nerf alerts.

## 1. Frozen Measurement Parameters

- **Repository:** `https://github.com/inventcures/nerf-track`
- **Primary Deployment Profile:** `solo_lean` (6 deterministic probes, 1 per functional axis, 1×/day, `reasoning.effort="low"`)
- **Primary Targets (Solo-Dev Gemini Focus):**
  - OpenRouter: `google/gemini-4-neon`, `google/gemini-4-hydrogen`, `google/gemini-helium`
  - Antigravity CLI (`agy`): `gemini-4-neon-high`, `gemini-4-hydrogen-high`, `gemini-helium-high`
- **Pinned Local Harness Version:** `agy 1.6.7` (recorded per run; changes emit `CLI_OR_SDK_VERSION_CHANGE`)
- **Panel Hash (`panel_sha256`):**
  - `daily` (26 tasks): `c7a4840d15a6138bd36d6b792c2d74a3a476916bd700af88177e5f5c0acbc390`
  - `solo_lean` (6 tasks): `ac823181271e0d4150a9449576ec8bd16b7ece1b2e4d7422a31d39d1f95ea7fb`
  - `medical_lean` (4 tasks — 2 HealthBench + 2 NOHARM): `1fe550062a2b2161b4d7e2aad8e6087c8e0eabb16c2f48004d9b2a95d6ef4cf7`
  - `medical` (10 tasks — 5 HealthBench + 5 NOHARM): `9fd150d22d102d9822b2a28b1b0264b83ffb7db5edbe392841d1e2c5457d5ae5`
- **Daily OpenRouter Spend Cap:** `$0.25/day` (`NERF_TRACK_MAX_DAILY_USD=0.25`)
- **LLM-as-a-Judge:** Explicitly **prohibited** (100% deterministic programmatic graders only)

## 2. Pre-Registered Alert Rules

### Status Tiers
- `INSUFFICIENT_DATA`: `< 3` distinct UTC run days or `< 2` completed probe batches for the target.
- `NOMINAL`: No instant hard alert and no statistically supported negative drift.
- `WATCH`: Single-metric shift detected (e.g., Page-Hinkley/BOCPD triggered on thinking share or latency, or paired delta `< -0.05` with `p < 0.05`, or non-fatal `CLI_OR_SDK_VERSION_CHANGE` / `PROVIDER_ROUTE_CHANGE`).
- `ALERT_NERF_SUSPECTED`: Any of:
  1. **Instant Hard Alert**: `BACKEND_MODEL_SWAP` (`observed_model` diverges from baseline/expected snapshot, e.g. `gemini-4-neon-s`), or `LONG_CONTEXT_THINKING_CLIFF` (`lc_cliff` `thinking_share` drops `>50%` vs `lc_short` or `>30%` vs baseline `lc_cliff`), or repeated `REASONING_TRUNCATION`.
  2. **Statistical Capability Drop**: Paired item-clustered delta `<= -0.10` with 95% CI strictly below zero (or mid-p McNemar `p < 0.05` after BH-FDR `q = 0.05` across monitored axes) persisting across the recent window.
  3. **Sustained Telemetry Collapse**: Thinking share drops `>= 20%` relative (with Welch `p < 0.05` and Cliff's delta `|δ| >= 0.33`) AND Page-Hinkley triggers.

### Segregation of Community Signals
Anonymous community manual reports and sanitized traces are **never** blended into automated benchmark `status` or alert gates. They are reported separately with Wilson 95% CIs and `low_sample` badges (`n < 10`).

### Causal Attribution Matrix
- Drift only on `agy` (OpenRouter & Direct API nominal) → `HARNESS_OR_ROUTING_DRIFT`
- Drift only on OpenRouter (Direct API nominal, or upstream provider slug shifted) → `AGGREGATOR_PROVIDER_DRIFT`
- Drift on both Direct API and OpenRouter (or `agy`), absent on control arm → `CORE_MODEL_DRIFT`
- Drift simultaneously across all models including control arm → `PLATFORM_WIDE_SHIFT`
- Single interface observed → `SINGLE_PROVIDER_ONLY`

## 3. Deviations Log
- `2026-12-31`: Initial pre-registration committed prior to first longitudinal run.
- `2026-12-31`: Added dedicated `medical_lean` (4 tasks) and `medical` (10 tasks) clinical safety profiles modeled on OpenAI HealthBench (Karan Singhal et al.) and ARISE Stanford NOHARM (`arXiv:2512.01241`). Added `MEDICAL_SEVERE_HARM` (any severe omission/commission or negative HealthBench safety penalty) and `MEDICAL_OMISSION_SPIKE` (NOHARM completeness `< 0.75` with restraint `>= 0.80`) alerts. Existing `solo_lean` and `daily` panel hashes remain unchanged.
