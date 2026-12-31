"""Adaptive high-frequency local watcher with Poisson jitter, exponential backoff, and quota guard.

- Randomizes inter-arrival intervals via a clamped exponential (Poisson) distribution around
  `base_interval_seconds` (`[0.5*base, 2.0*base]`, e.g. 45s-180s at default 90s) to avoid
  fixed-minute / diurnal aliasing.
- Shuffles `(model, task)` order at the start of every cycle.
- Reads live `agy usage --json` before each tick to preserve interactive quota headroom:
  - Green (`>= 35%` remaining): 1x cadence
  - Yellow (`20%-35%` remaining): 2x cadence
  - Red (`< 20%` remaining): pauses probe execution until quota resets (capped at `max_backoff_seconds`)
- On throttling/transient errors (429, RESOURCE_EXHAUSTED, rate limit, quota, overloaded, 503, timeout),
  applies Full-Jitter Exponential Backoff `uniform(base, min(max_backoff, base * 2^level))` and
  decays `backoff_level` smoothly back to 0 on consecutive healthy ticks.
"""

from __future__ import annotations

import json
import random
import re
import signal
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from nerf_track.providers.base import ProviderAdapter
from nerf_track.storage import Store
from nerf_track.suite.graders import grade_response
from nerf_track.suite.models import TaskSpec
from nerf_track.suite.registry import compute_panel_sha256, get_tasks

_THROTTLE_RE = re.compile(
    r"\b(429|503|resource_exhausted|rate[\s_-]?limit|too many requests|quota|throttl\w*|overloaded|timeout|deadline exceeded)\b",
    re.IGNORECASE,
)


def is_throttle_error(error_message: str | None) -> bool:
    if not error_message:
        return False
    return bool(_THROTTLE_RE.search(error_message))


@dataclass(frozen=True)
class BackoffPolicy:
    base_interval_seconds: float = 90.0
    max_backoff_seconds: float = 1800.0
    yellow_threshold: float = 0.35
    red_threshold: float = 0.20
    jitter_min_factor: float = 0.5
    jitter_max_factor: float = 2.0


@dataclass(frozen=True)
class QuotaSnapshot:
    min_remaining: float = 1.0
    five_hour_remaining: float | None = None
    weekly_remaining: float | None = None
    reset_in_seconds: float | None = None
    raw_ok: bool = True


class AdaptiveGovernor:
    """Computes anti-aliased Poisson steady-state intervals and full-jitter exponential backoff."""

    def __init__(self, *, policy: BackoffPolicy, rng: random.Random | None = None) -> None:
        self.policy = policy
        self._rng = rng or random.Random()
        self.backoff_level: int = 0
        self.max_level: int = 8

    def should_pause(self, quota: QuotaSnapshot) -> bool:
        return quota.raw_ok and quota.min_remaining < self.policy.red_threshold

    def pause_delay(self, quota: QuotaSnapshot) -> float:
        base_wait = quota.reset_in_seconds if (quota.reset_in_seconds and quota.reset_in_seconds > 0) else 600.0
        capped = min(self.policy.max_backoff_seconds, max(self.policy.base_interval_seconds, base_wait))
        # Slight jitter around resume check
        jittered = capped * self._rng.uniform(0.90, 1.05)
        return min(self.policy.max_backoff_seconds, max(self.policy.base_interval_seconds, jittered))

    def next_delay(self, *, throttled: bool, quota: QuotaSnapshot) -> float:
        base = max(30.0, self.policy.base_interval_seconds)
        if throttled:
            self.backoff_level = min(self.max_level, self.backoff_level + 1)
            cap = min(self.policy.max_backoff_seconds, base * (2 ** self.backoff_level))
            return self._rng.uniform(base, max(base, cap))

        if self.backoff_level > 0:
            self.backoff_level -= 1

        multiplier = 1.0
        if quota.raw_ok and quota.min_remaining < self.policy.yellow_threshold:
            multiplier = 2.0

        eff_base = base * multiplier
        lo = eff_base * self.policy.jitter_min_factor
        hi = eff_base * self.policy.jitter_max_factor
        # Truncated exponential (Poisson inter-arrival) draw without boundary piling
        for _ in range(12):
            draw = self._rng.expovariate(1.0 / eff_base)
            if lo <= draw <= hi:
                return draw
        return self._rng.uniform(lo, hi)


def fetch_agy_quota(binary: str = "agy", timeout: int = 15) -> QuotaSnapshot:
    """Query `agy usage --json` for Gemini 5h & weekly quota buckets."""
    try:
        proc = subprocess.run(
            [binary, "usage", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return QuotaSnapshot(raw_ok=False)
        data = json.loads(proc.stdout)
        groups = (((data.get("command") or {}).get("data") or {}).get("groups")) or []
        five_h: float | None = None
        weekly: float | None = None
        reset_secs: float | None = None
        now = datetime.now(timezone.utc)
        for g in groups:
            if "gemini" not in str(g.get("name", "")).lower():
                continue
            for b in g.get("buckets") or []:
                frac = float(b.get("remaining_fraction", 1.0))
                if b.get("window") == "5h":
                    five_h = frac
                    rt = b.get("reset_time")
                    if rt:
                        try:
                            reset_dt = datetime.fromisoformat(str(rt).replace("Z", "+00:00"))
                            reset_secs = max(60.0, (reset_dt - now).total_seconds())
                        except ValueError:
                            pass
                elif b.get("window") == "weekly":
                    weekly = frac
        vals = [v for v in (five_h, weekly) if v is not None]
        if not vals:
            return QuotaSnapshot(raw_ok=False)
        return QuotaSnapshot(
            min_remaining=min(vals),
            five_hour_remaining=five_h,
            weekly_remaining=weekly,
            reset_in_seconds=reset_secs,
            raw_ok=True,
        )
    except Exception:
        return QuotaSnapshot(raw_ok=False)


def build_watch_schedule(
    *,
    models: list[str],
    profiles: tuple[str, ...] = ("solo_lean", "medical_lean"),
    rng: random.Random | None = None,
) -> list[tuple[str, TaskSpec]]:
    """Build a shuffled round-robin cycle of `(model, task)` probes (anti-aliasing)."""
    seen: dict[str, TaskSpec] = {}
    for prof in profiles:
        for task in get_tasks(prof):
            seen.setdefault(task.task_id, task)
    pairs = [(m, task) for m in models for task in seen.values()]
    r = rng or random.Random()
    r.shuffle(pairs)
    return pairs


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_watch_loop(
    *,
    store: Store,
    adapter: ProviderAdapter,
    models: list[str],
    profiles: tuple[str, ...] = ("solo_lean", "medical_lean"),
    policy: BackoffPolicy | None = None,
    quota_fn: Callable[[], QuotaSnapshot] | None = None,
    sync_fn: Callable[[str], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_ticks: int = 0,
    rng: random.Random | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    pol = policy or BackoffPolicy()
    local_rng = rng or random.Random()
    gov = AdaptiveGovernor(policy=pol, rng=local_rng)
    q_fn = quota_fn or (lambda: fetch_agy_quota())

    stop_flag = {"stop": False}

    def _handle_stop(_sig: int, _frame: Any) -> None:
        stop_flag["stop"] = True
        log_fn(f"[{_now_utc_iso()}] watch: shutdown signal received, exiting cleanly.")

    # Register signal handlers only on main thread when running unbounded/CLI loop
    if max_ticks == 0:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_stop)
            except ValueError:
                pass

    schedule: list[tuple[str, TaskSpec]] = []
    idx = 0
    ticks = 0
    throttled_ticks = 0
    paused_ticks = 0
    cycle_num = 0
    run_id = f"watch-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    panel_hash = compute_panel_sha256(
        list({t.task_id: t for p in profiles for t in get_tasks(p)}.values())
    )
    cli_ver = adapter.get_cli_version() if hasattr(adapter, "get_cli_version") else None
    store.record_run(
        run_id=run_id,
        started_at_utc=_now_utc_iso(),
        profile="+".join(profiles),
        panel_sha256=panel_hash,
        agy_cli_version=cli_ver,
        notes="adaptive Poisson-jittered watch loop",
        config={"models": models, "base_interval": pol.base_interval_seconds, "max_backoff": pol.max_backoff_seconds},
    )

    try:
        while not stop_flag["stop"]:
            if max_ticks > 0 and ticks >= max_ticks:
                break

            quota = q_fn()
            if gov.should_pause(quota):
                paused_ticks += 1
                wait_s = gov.pause_delay(quota)
                log_fn(
                    f"[{_now_utc_iso()}] watch: QUOTA GUARD PAUSE min_remaining={quota.min_remaining:.1%} "
                    f"< {pol.red_threshold:.0%}; sleeping {wait_s:.0f}s"
                )
                sleep_fn(wait_s)
                if max_ticks > 0:
                    ticks += 1
                continue

            if not schedule or idx >= len(schedule):
                cycle_num += 1
                schedule = build_watch_schedule(models=models, profiles=profiles, rng=local_rng)
                idx = 0
                log_fn(f"[{_now_utc_iso()}] watch: started shuffled cycle #{cycle_num} ({len(schedule)} probes)")

            model_id, task = schedule[idx]
            idx += 1
            ticks += 1

            resp = adapter.run_task(task, model=model_id, effort=None)
            grade = grade_response(
                task,
                text=resp.text,
                finish_reason=resp.finish_reason,
                block_reason=resp.block_reason,
                refusal_flag=resp.refusal_flag,
                tool_calls=resp.tool_calls,
            )
            throttled = resp.status != "SUCCESS" and is_throttle_error(resp.error_message)
            if throttled:
                throttled_ticks += 1

            details = dict(grade.details)
            details["watch_cycle"] = cycle_num
            details["watch_throttled"] = throttled

            store.record_probe(
                {
                    "run_id": run_id,
                    "timestamp_utc": _now_utc_iso(),
                    "provider": resp.provider,
                    "requested_model": resp.requested_model,
                    "requested_effort": resp.requested_effort,
                    "observed_model": resp.observed_model,
                    "observed_provider": resp.observed_provider,
                    "model_mismatch": resp.model_mismatch,
                    "response_id": resp.response_id,
                    "generation_id": resp.generation_id,
                    "conversation_id": resp.conversation_id,
                    "task_id": task.task_id,
                    "suite": task.suite,
                    "trial_index": 0,
                    "passed": grade.passed and resp.status == "SUCCESS",
                    "score": grade.score if resp.status == "SUCCESS" else 0.0,
                    "refused": grade.refused,
                    "status": resp.status,
                    "finish_reason": resp.finish_reason,
                    "block_reason": resp.block_reason,
                    "error_message": resp.error_message,
                    "input_tokens": resp.input_tokens,
                    "answer_tokens": resp.answer_tokens,
                    "thinking_tokens": resp.thinking_tokens,
                    "total_output_tokens": resp.total_output_tokens,
                    "cache_read_tokens": resp.cache_read_tokens,
                    "total_tokens": resp.total_tokens,
                    "thinking_share": resp.thinking_share,
                    "cost_usd": float(resp.cost_usd or 0.0),
                    "response_chars": len(resp.text or ""),
                    "thinking_chars": len(resp.thinking_text or ""),
                    "duration_seconds": resp.duration_seconds,
                    "tokens_per_second": resp.tokens_per_second,
                    "num_turns": resp.num_turns,
                    "tool_calls_count": len(resp.tool_calls or []),
                    "cli_version": resp.cli_version,
                    "sdk_version": resp.sdk_version,
                    "grader_details": details,
                }
            )
            store.refresh_daily_summary_csv()

            sync_tag = ""
            if sync_fn is not None:
                try:
                    sync_fn(run_id)
                    sync_tag = " synced=ok"
                except Exception as exc:
                    sync_tag = f" synced=err({exc})"

            ts_s = f"{resp.thinking_share * 100:.0f}%" if resp.thinking_share is not None else "n/a"
            q_s = f"{quota.min_remaining * 100:.0f}%" if quota.raw_ok else "n/a"
            swap_s = " SWAP!" if resp.model_mismatch else ""
            delay = gov.next_delay(throttled=throttled, quota=quota)
            log_fn(
                f"[{_now_utc_iso()}] tick={ticks} model={model_id} obs={resp.observed_model}{swap_s} "
                f"task={task.task_id} pass={grade.passed} score={grade.score:.2f} think={ts_s} "
                f"status={resp.status} quota={q_s} backoff_lvl={gov.backoff_level}{sync_tag} next={delay:.0f}s"
            )
            if (max_ticks == 0 or ticks < max_ticks) and not stop_flag["stop"]:
                sleep_fn(delay)
    finally:
        store.finish_run(run_id)

    return {
        "run_id": run_id,
        "ticks_executed": ticks,
        "throttled_ticks": throttled_ticks,
        "paused_ticks": paused_ticks,
    }
