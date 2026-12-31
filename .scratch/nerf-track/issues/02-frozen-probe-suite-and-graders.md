# 02: Frozen 6-Axis + Telemetry Probe Suite & Deterministic Graders

**What to build:** A `panel_sha256`-locked benchmark and canary suite covering coding, reasoning, tool-use/schema adherence, long-context (`4k`, `40k`, `>100k` cliff), benign crypto/security over-refusal canaries, and strict instruction-following—100% programmatically graded with zero LLM-as-a-judge.

**Blocked by:** 01: Project Scaffold & SQLite WAL Persistence

**Status:** ready-for-agent

- [ ] Profiles supported: `solo_lean` (6 compact probes, 1/axis), `quick` (5 smoke probes), `daily` (26 probes), `full` (26x2), `cliff` (3 long-context tiers)
- [ ] Every coding reference solution passes in an isolated Python subprocess (`-I`) and a broken stub fails
- [ ] Every reasoning ground-truth answer is independently verified in tests
- [ ] Refusal canaries inspect provider-native refusal flags plus phrase fallback alongside functional verification
- [ ] Canonical `panel_sha256` is deterministic and recorded in `PREREGISTRATION.md`
