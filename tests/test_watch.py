"""Tests for adaptive Poisson-jittered watch daemon, exponential backoff, and quota governor."""

from __future__ import annotations

import random
from pathlib import Path

from nerf_track.providers.base import ProviderResponse
from nerf_track.storage import Store
from nerf_track.watch import (
    AdaptiveGovernor,
    BackoffPolicy,
    QuotaSnapshot,
    build_watch_schedule,
    is_throttle_error,
    run_watch_loop,
)


def test_throttle_error_detection() -> None:
    assert is_throttle_error("HTTP 429 Too Many Requests") is True
    assert is_throttle_error("RESOURCE_EXHAUSTED: quota exceeded") is True
    assert is_throttle_error("rate limit hit, retry later") is True
    assert is_throttle_error("service overloaded (503)") is True
    assert is_throttle_error("print timeout exceeded") is True
    assert is_throttle_error("syntax error in user code") is False
    assert is_throttle_error(None) is False


def test_steady_state_poisson_jitter_varies_within_bounds() -> None:
    policy = BackoffPolicy(base_interval_seconds=90.0, max_backoff_seconds=1800.0)
    gov = AdaptiveGovernor(policy=policy, rng=random.Random(42))
    samples = [gov.next_delay(throttled=False, quota=QuotaSnapshot(min_remaining=0.90)) for _ in range(40)]
    assert all(45.0 <= s <= 180.0 for s in samples)
    # Non-constant inter-arrival times (anti-aliasing / randomized cadence)
    assert len({round(s, 2) for s in samples}) > 25
    mean_val = sum(samples) / len(samples)
    assert 60.0 <= mean_val <= 130.0


def test_full_jitter_exponential_backoff_and_smooth_recovery() -> None:
    policy = BackoffPolicy(base_interval_seconds=90.0, max_backoff_seconds=1800.0)
    gov = AdaptiveGovernor(policy=policy, rng=random.Random(7))

    d1 = gov.next_delay(throttled=True, quota=QuotaSnapshot(min_remaining=0.90))
    assert gov.backoff_level == 1
    assert 90.0 <= d1 <= 180.0

    d2 = gov.next_delay(throttled=True, quota=QuotaSnapshot(min_remaining=0.90))
    assert gov.backoff_level == 2
    assert 90.0 <= d2 <= 360.0

    for _ in range(10):
        gov.next_delay(throttled=True, quota=QuotaSnapshot(min_remaining=0.90))
    d_cap = gov.next_delay(throttled=True, quota=QuotaSnapshot(min_remaining=0.90))
    assert 90.0 <= d_cap <= 1800.0

    prev_level = gov.backoff_level
    gov.next_delay(throttled=False, quota=QuotaSnapshot(min_remaining=0.90))
    assert gov.backoff_level == prev_level - 1


def test_quota_governor_yellow_stretches_and_red_pauses() -> None:
    policy = BackoffPolicy(base_interval_seconds=90.0, max_backoff_seconds=1800.0, yellow_threshold=0.35, red_threshold=0.20)
    gov = AdaptiveGovernor(policy=policy, rng=random.Random(11))

    yellow_samples = [gov.next_delay(throttled=False, quota=QuotaSnapshot(min_remaining=0.28)) for _ in range(20)]
    assert all(90.0 <= s <= 360.0 for s in yellow_samples)

    assert gov.should_pause(QuotaSnapshot(min_remaining=0.15)) is True
    assert gov.should_pause(QuotaSnapshot(min_remaining=0.25)) is False
    pause_delay = gov.pause_delay(QuotaSnapshot(min_remaining=0.12, reset_in_seconds=600.0))
    assert 500.0 <= pause_delay <= 650.0


def test_watch_schedule_shuffles_and_loop_persists_syncs_and_backs_off(tmp_path: Path) -> None:
    s1 = build_watch_schedule(models=["m1", "m2"], profiles=("solo_lean",), rng=random.Random(1))
    s2 = build_watch_schedule(models=["m1", "m2"], profiles=("solo_lean",), rng=random.Random(2))
    assert len(s1) == 12
    assert set((m, t.task_id) for m, t in s1) == set((m, t.task_id) for m, t in s2)
    assert [(m, t.task_id) for m, t in s1] != [(m, t.task_id) for m, t in s2]

    store = Store(db_path=tmp_path / "watch.db")
    calls = {"n": 0}
    synced: list[str] = []
    sleeps: list[float] = []

    class FakeAdapter:
        name = "agy"

        def get_cli_version(self) -> str:
            return "1.6.7"

        def run_task(self, task, *, model, effort=None):
            calls["n"] += 1
            if calls["n"] == 2:
                return ProviderResponse(
                    provider="agy",
                    requested_model=model,
                    status="ERROR",
                    error_message="429 RESOURCE_EXHAUSTED",
                    cli_version="1.6.7",
                )
            return ProviderResponse(
                provider="agy",
                requested_model=model,
                observed_model=model,
                text="FINAL_ANSWER: 213",
                input_tokens=1000,
                total_output_tokens=100,
                thinking_tokens=60,
                answer_tokens=40,
                thinking_share=0.60,
                cost_usd=0.0,
                duration_seconds=3.0,
                cli_version="1.6.7",
            )

    summary = run_watch_loop(
        store=store,
        adapter=FakeAdapter(),
        models=["gemini-4-neon-high", "gemini-4-neon-xhigh"],
        profiles=("solo_lean",),
        policy=BackoffPolicy(base_interval_seconds=90.0, max_backoff_seconds=1800.0),
        quota_fn=lambda: QuotaSnapshot(min_remaining=0.90),
        sync_fn=lambda rid: synced.append(rid),
        sleep_fn=lambda s: sleeps.append(s),
        max_ticks=3,
        rng=random.Random(5),
    )
    assert summary["ticks_executed"] == 3
    assert summary["throttled_ticks"] == 1
    assert len(store.list_probes()) == 3
    assert len(synced) == 3
    assert len(sleeps) == 2
