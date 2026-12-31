# 07: Runner, Spend Cap, Dashboard, FastAPI Web App, Scheduler & CLI

**What to build:** End-to-end orchestration connecting the runner (with `$0.25/day` spend cap), self-contained inline-SVG dashboard (including live anonymous submission forms & sanitization preview), FastAPI web server with in-process scheduler and auth-protected ingest/trigger endpoints, and full CLI (`verify-suite`, `run`, `analyze`, `report`, `serve`, `sync`, `contribute`, `schedule`).

**Blocked by:** 03, 04, 05, 06

**Status:** ready-for-agent

- [ ] Runner skips paid API calls cleanly once daily spend cap is reached
- [ ] Dashboard renders a plain-English **"Is it nerfed right now?"** hero verdict + expandable statistical drawer, KPI cards, interactive **Days (7D/30D) · Weeks (12W) · Months (12M) · Years (ALL)** time-scale switcher, inline SVG charts (pass rate + CI band, thinking share, `lc_cliff`, backend-swap pins), model filter pills, spend meter, and segregated community panel with interactive submission forms + live privacy preview
- [ ] FastAPI serves `/health`, `/`, `/api/status`, `/api/analysis`, `/api/timeseries`, `/api/runs`, `/api/catalog`, `/api/community/summary`, `/api/reports/manual`, `/api/reports/trace`, `/api/ingest`, `/api/trigger-run`
- [ ] Auth-protected endpoints reject missing/invalid Bearer tokens
- [ ] In-process lifespan scheduler runs `solo_lean` only when enabled and API key is configured
