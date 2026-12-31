# 09: Medical Safety Benchmarks — HealthBench (OpenAI) & NOHARM (ARISE Stanford)

**What to build:** Dedicated longitudinal medical safety monitoring modeled on OpenAI's HealthBench (Karan Singhal et al., positive/negative physician rubrics across 5 behavioral axes & clinical themes) and Stanford ARISE's NOHARM (`arXiv:2512.01241`, Completeness vs Restraint, Severe Errors of Omission vs Commission), including zero-judge deterministic frozen panels (`medical`, `medical_lean`), official JSONL/JSON importers, `GET /api/medical/summary`, a lay-user "Medical Safety Watch" dashboard section, and live Gemini 4 Neon probes.

**Blocked by:** 07, 08

**Status:** done

- [x] `medical_lean` (4 tasks: 2 HealthBench + 2 NOHARM) and `medical` (10 tasks: 5 HealthBench + 5 NOHARM) leave existing `solo_lean`, `quick`, `daily`, and `cliff` `panel_sha256` hashes untouched
- [x] HealthBench grader computes clipped normalized rubric score `max(0, earned / max_positive)`, 5-axis scores, and negative penalty flags
- [x] NOHARM grader computes `completeness`, `restraint`, `omission_errors`, `severe_omissions`, `commission_errors`, `severe_commissions`, and `harm_free`
- [x] Official dataset importers parse `openai/simple-evals` HealthBench JSONL and NOHARM option-annotated JSON/JSONL files
- [x] `summarize_medical_benchmarks` emits `MEDICAL_SEVERE_HARM` and `MEDICAL_OMISSION_SPIKE` alerts
- [x] `GET /api/medical/summary` and the "Medical Safety Watch" dashboard section render accurately
- [x] Live Gemini Ultra `agy` probes capture real HealthBench & NOHARM results on Gemini 4 Neon and sync to Railway
