# 04: Antigravity CLI (`agy`) & Direct Gemini API Providers

**What to build:** Adapters for local headless Antigravity CLI (`agy`) probing (capturing `stream-json` usage + `transcript_full.jsonl` `PLANNER_RESPONSE.model` to detect silent backend swaps like `gemini-4-neon-s`) and direct Gemini API (`google-genai` SDK) probing.

**Blocked by:** 02, 03

**Status:** ready-for-agent

- [ ] `agy` adapter uses stdin transport safely for prompts larger than 32 KB (verified against `agy 1.6.7`)
- [ ] `agy` adapter parses NDJSON events and `transcript_full.jsonl`, flagging `model_mismatch` on backend swaps
- [ ] Direct Gemini API adapter configures `ThinkingConfig`, runs multi-turn tools, and records `model_version`, `thoughts_token_count`, and `block_reason`
- [ ] Both adapters normalize token accounting to the shared `ProviderResponse` contract
