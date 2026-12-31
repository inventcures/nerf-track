# 10: Adaptive High-Frequency `nerf-track watch` Daemon

**What to build:** Continuous, quota-safe local `agy` monitoring daemon with randomized Poisson inter-arrival jitter (`45s–180s`, mean ~`90s` by default), shuffled per-cycle `(model, task)` rotation (avoiding fixed-minute aliasing), live `agy usage --json` quota governor (Green `>=35%` = 1×, Yellow `20–35%` = 2×, Red `<20%` = pause), Full-Jitter Exponential Backoff on throttling/errors (`base * 2^k` capped at `30m`), smooth decay on recovery, and automatic live sync to Railway.

**Blocked by:** 07, 08, 09

**Status:** done

- [x] Steady-state intervals draw from a clamped Poisson/exponential distribution around `base_interval_seconds` (`[0.5*base, 2.0*base]`)
- [x] Throttle errors (`429`, `RESOURCE_EXHAUSTED`, `rate limit`, `quota`, `overloaded`, `503`, `timeout`) trigger Full-Jitter Exponential Backoff up to `max_backoff_seconds`
- [x] Consecutive clean passes decay `backoff_level` smoothly back to 0
- [x] Quota governor reads `agy usage --json`, doubles interval at Yellow (`20–35%`), and pauses probe execution at Red (`<20%`)
- [x] `build_watch_schedule` shuffles `(model, task)` order every cycle
- [x] `nerf-track watch` CLI + `scripts/run_local_agy_watch.sh` launch cleanly and auto-sync each tick to Railway
