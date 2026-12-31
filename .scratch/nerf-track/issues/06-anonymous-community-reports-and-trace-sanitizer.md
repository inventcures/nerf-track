# 06: Anonymous Community Reports & Privacy-First Trace Sanitizer

**What to build:** Validation, PII/secret scrubbing, multi-format trace sanitization (`agy_transcript`, `agy_json`, `openrouter_json`, `gemini_api_json`), deduplication, ephemeral salted rate limiting, and NerfCheck-style community signal aggregation strictly segregated from automated benchmark alerts.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Manual report validator enforces symptom taxonomy, severity bounds, and scrubs keys/emails/URL tokens
- [ ] Trace sanitizer strips all prompt text, response text, thinking text, tool arguments, paths, keys, and conversation/user IDs across all 4 formats
- [ ] Produces deterministic `dedup_hash` for trace deduplication
- [ ] Community aggregator computes rolling counts, Wilson 95% CIs, `low_sample` flags (`n < 10`), and trace `thinking_share` medians
- [ ] Rate limiter uses ephemeral hourly-rotated salted hashes with zero IP persistence
