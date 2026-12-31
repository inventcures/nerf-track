# 08: Live `agy` Smoke Run, Deployment Artifacts, Code Review & Railway PoC Deploy

**What to build:** Real local Antigravity CLI smoke run, `Dockerfile` + `railway.toml` + cron sync script + `README.md`, Matt Pocock code review pass, final push to public GitHub repo, live Railway PoC deployment, and synced real `gemini-4-neon-high` telemetry on the live dashboard.

**Blocked by:** 07

**Status:** ready-for-agent

- [ ] Full `pytest` suite and `nerf-track verify-suite` pass with zero errors
- [ ] Live local `agy` smoke test records real `observed_model`, `thinking_tokens`, `thinking_share`, and graded scores
- [ ] `Dockerfile`, `railway.toml`, `scripts/run_local_agy_sync.sh`, and `README.md` are committed cleanly with zero secrets
- [ ] Railway PoC deploys cleanly, `/health` returns `200 OK`, `/` serves the dashboard, and synced `agy` smoke data appears in `/api/status`
