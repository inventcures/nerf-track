# 03: OpenRouter Adapter & Multi-Family Model Catalog

**What to build:** A general OpenRouter adapter and multi-family model catalog supporting Gemini (`neon`, `hydrogen`, `helium`, `carbon`), Qwen, Kimi, Claude, ChatGPT, and arbitrary OpenRouter slugs, capturing reasoning tokens, cost, provider routing metadata, and post-hoc generation details.

**Blocked by:** 01, 02

**Status:** ready-for-agent

- [ ] Catalog exposes Gemini, Qwen, Kimi, Claude, and ChatGPT presets with reference per-1M pricing metadata
- [ ] OpenRouter adapter sends `reasoning.effort`, `X-OpenRouter-Metadata: enabled`, optional provider routing, and handles multi-turn `tools`
- [ ] Truncated reasoning (`finish_reason == "length"`) and refusal flags are captured explicitly
- [ ] Optional `GET /api/v1/generation?id=...` enrichment retries on 404 with backoff
- [ ] Token math normalizes `thinking_share` consistently and records exact `cost_usd`
