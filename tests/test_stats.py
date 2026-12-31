"""Tests at the Statistical Drift & Attribution Seam (nerf_track.stats.drift)."""

from __future__ import annotations

from nerf_track.stats.drift import (
    analyze_provider_series,
    benjamini_hochberg,
    bocpd_bernoulli,
    cliffs_delta,
    diagnose_divergence,
    mcnemar_mid_p,
    page_hinkley_detect,
    paired_item_clustered_diff,
    welch_t_test,
    wilson_interval,
)


def test_wilson_interval_known_values() -> None:
    lo, hi = wilson_interval(7, 10)
    assert 0.39 <= lo <= 0.41
    assert 0.88 <= hi <= 0.90
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0 and hi0 > 0.2
    lo1, hi1 = wilson_interval(10, 10)
    assert hi1 == 1.0 and lo1 < 0.8


def test_paired_item_clustered_diff_and_mcnemar_mid_p() -> None:
    base = {f"t{i}": [1.0, 1.0] for i in range(10)}
    recent = {f"t{i}": ([0.0, 0.0] if i < 4 else [1.0, 1.0]) for i in range(10)}
    res = paired_item_clustered_diff(base, recent)
    assert abs(res["delta"] - (-0.4)) < 1e-6
    assert res["n_items"] == 10
    assert res["ci95_high"] < 0.0

    # b=0, c=8 -> clearly significant drop
    p_sig = mcnemar_mid_p(0, 8)
    assert p_sig < 0.01
    # b=4, c=4 -> symmetric null
    p_null = mcnemar_mid_p(4, 4)
    assert p_null > 0.9


def test_page_hinkley_and_bocpd_detect_shift_not_noise() -> None:
    stationary = [0.44, 0.43, 0.45, 0.44, 0.42, 0.45, 0.44, 0.43, 0.44, 0.45]
    trig_s, _, _ = page_hinkley_detect(stationary, delta=0.01, threshold=0.25, direction="down")
    assert not trig_s

    collapse = [0.44, 0.44, 0.45, 0.43, 0.44, 0.44, 0.30, 0.28, 0.29, 0.27, 0.28, 0.26]
    trig_c, cp_idx, _ = page_hinkley_detect(collapse, delta=0.01, threshold=0.25, direction="down")
    assert trig_c and cp_idx is not None and 5 <= cp_idx <= 9

    binary = [1] * 12 + [0] * 12
    bocpd = bocpd_bernoulli(binary, hazard=0.05)
    assert bocpd["peak_cp_prob"] > 0.4


def test_welch_t_test_cliffs_delta_and_bh_fdr() -> None:
    # Strongly separated distributions
    a = [0.42, 0.44, 0.45, 0.43, 0.46, 0.44, 0.45, 0.43]
    b = [0.29, 0.31, 0.30, 0.28, 0.32, 0.30, 0.29, 0.31]
    res = welch_t_test(a, b)
    assert res["t_stat"] < -10.0 or res["t_stat"] > 10.0
    assert res["p_value"] < 0.001
    assert abs(cliffs_delta(a, b)) == 1.0

    # Identical distributions
    res_eq = welch_t_test(a, a)
    assert res_eq["p_value"] > 0.99

    rejected = benjamini_hochberg([0.001, 0.01, 0.20, 0.80], q=0.05)
    assert rejected == [True, True, False, False]


def _make_day_rows(
    day: str,
    provider: str,
    model: str,
    *,
    observed_model: str | None = None,
    pass_all: bool = True,
    thinking_share: float = 0.44,
    cliff_share: float | None = None,
    cli_version: str | None = "1.6.7",
) -> list[dict]:
    obs = observed_model or model
    out = []
    for task_id, suite in [
        ("code_lru_ttl", "coding"),
        ("reason_crt_schedule", "reasoning"),
        ("lc_short", "long_context"),
        ("lc_cliff", "long_context"),
    ]:
        ts = cliff_share if (task_id == "lc_cliff" and cliff_share is not None) else thinking_share
        out.append(
            {
                "timestamp_utc": f"{day}T06:00:00Z",
                "provider": provider,
                "requested_model": model,
                "observed_model": obs,
                "observed_provider": "google-antigravity" if provider == "agy" else "google-ai-studio",
                "model_mismatch": obs != model,
                "task_id": task_id,
                "suite": suite,
                "passed": pass_all,
                "score": 1.0 if pass_all else 0.0,
                "refused": False,
                "thinking_share": ts,
                "duration_seconds": 3.0,
                "cost_usd": 0.0 if provider == "agy" else 0.01,
                "cli_version": cli_version,
                "sdk_version": "agy-1.6.7" if provider == "agy" else "openrouter-http",
                "grader_details": {},
            }
        )
    return out


def test_instant_hard_alerts_backend_swap_and_long_context_cliff() -> None:
    rows = []
    for d in range(1, 5):
        rows.extend(_make_day_rows(f"2026-12-{d:02d}", "agy", "gemini-4-neon-xhigh", thinking_share=0.44, cliff_share=0.40))
    # Inject silent backend swap to gemini-4-neon-s and >100k thinking cliff on day 5
    rows.extend(
        _make_day_rows(
            "2026-12-05",
            "agy",
            "gemini-4-neon-xhigh",
            observed_model="gemini-4-neon-s",
            thinking_share=0.32,
            cliff_share=0.05,
        )
    )
    report = analyze_provider_series(rows)
    alert_codes = {a["code"] for a in report["alerts"]}
    assert report["status"] == "ALERT_NERF_SUSPECTED"
    assert "BACKEND_MODEL_SWAP" in alert_codes
    assert "LONG_CONTEXT_THINKING_CLIFF" in alert_codes


def test_diagnose_divergence_distinguishes_harness_vs_core_drift() -> None:
    agy_alert = {
        "provider": "agy",
        "requested_model": "gemini-4-neon-high",
        "status": "ALERT_NERF_SUSPECTED",
        "alerts": [{"code": "BACKEND_MODEL_SWAP", "severity": "alert", "message": "swap"}],
    }
    or_ok = {
        "provider": "openrouter",
        "requested_model": "google/gemini-4-neon",
        "status": "NOMINAL",
        "alerts": [],
    }
    assert diagnose_divergence([agy_alert, or_ok])["regime"] == "HARNESS_OR_ROUTING_DRIFT"

    or_alert = {
        "provider": "openrouter",
        "requested_model": "google/gemini-4-neon",
        "status": "ALERT_NERF_SUSPECTED",
        "alerts": [{"code": "PROVIDER_ROUTE_CHANGE", "severity": "alert", "message": "route"}],
    }
    api_ok = {
        "provider": "gemini_api",
        "requested_model": "gemini-4-neon",
        "status": "NOMINAL",
        "alerts": [],
    }
    assert diagnose_divergence([or_alert, api_ok])["regime"] == "AGGREGATOR_PROVIDER_DRIFT"

    api_alert = {
        "provider": "gemini_api",
        "requested_model": "gemini-4-neon",
        "status": "ALERT_NERF_SUSPECTED",
        "alerts": [{"code": "ACCURACY_DROP", "severity": "alert", "message": "drop"}],
    }
    assert diagnose_divergence([or_alert, api_alert])["regime"] == "CORE_MODEL_DRIFT"
    assert diagnose_divergence([or_ok, api_ok])["regime"] == "NO_DRIFT"
    assert diagnose_divergence([or_ok])["regime"] == "SINGLE_PROVIDER_ONLY"
