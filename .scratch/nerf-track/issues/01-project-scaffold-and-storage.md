# 01: Project Scaffold & SQLite WAL Persistence

**What to build:** Python project scaffolding (`pyproject.toml`, `uv.lock`, package layout) and an append-only SQLite WAL persistence layer with JSONL/CSV exports, daily spend tracking, and tables for automated runs, probe results, anonymous manual reports, and deduplicated sanitized traces.

**Blocked by:** None (can start immediately)

**Status:** done

- [x] `uv sync` and `uv run pytest` succeed cleanly
- [x] SQLite initializes in WAL mode with `busy_timeout=5000`
- [x] Runs and probe results round-trip cleanly with JSONL and daily CSV exports
- [x] `get_daily_spend_usd(date_utc)` accurately sums recorded API cost for spend-cap enforcement
- [x] Manual reports and anonymous traces persist with `dedup_hash` uniqueness enforcement
