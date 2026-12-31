"""Pure-Python statistical drift engine & multi-timescale longitudinal aggregator.

Implements:
- Wilson score binomial confidence intervals (never Wald)
- Evan Miller item-clustered paired window SEs (arXiv:2411.00640)
- Exact mid-p McNemar test for small discordant counts
- Page-Hinkley / CUSUM sequential change-point detection
- Beta-Bernoulli Bayesian Online Changepoint Detection (BOCPD)
- Welch's t-test (pure-Python regularized incomplete beta) + Cliff's delta
- Benjamini-Hochberg FDR control
- Instant zero-lag alerts (backend swap, provider route change, >100k cliff, CLI change, truncation)
- Cross-interface causal attribution & multi-scale (day/week/month/year) time-series bucketing
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Any


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def paired_item_clustered_diff(
    baseline_by_task: dict[str, list[float]],
    recent_by_task: dict[str, list[float]],
) -> dict[str, Any]:
    """Compute paired item-clustered mean difference (recent - baseline) per Miller arXiv:2411.00640."""
    shared = sorted(set(baseline_by_task.keys()) & set(recent_by_task.keys()))
    n = len(shared)
    if n == 0:
        return {"n_items": 0, "delta": 0.0, "se": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "ci99_low": 0.0, "ci99_high": 0.0}
    diffs = []
    for tid in shared:
        b = baseline_by_task[tid]
        r = recent_by_task[tid]
        diffs.append((sum(r) / len(r)) - (sum(b) / len(b)))
    mean_d = sum(diffs) / n
    if n == 1:
        se = 0.0
    else:
        var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var_d / n)
    return {
        "n_items": n,
        "delta": mean_d,
        "se": se,
        "ci95_low": mean_d - 1.959964 * se,
        "ci95_high": mean_d + 1.959964 * se,
        "ci99_low": mean_d - 2.575829 * se,
        "ci99_high": mean_d + 2.575829 * se,
    }


def mcnemar_mid_p(b: int, c: int) -> float:
    """Two-sided mid-p McNemar test for paired binary discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use log-space binomial probabilities for numerical stability
    log_denom = n * math.log(2.0)

    def binom_pmf(i: int) -> float:
        return math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom)

    one_sided_exact = sum(binom_pmf(i) for i in range(0, k + 1))
    mid_p = 2.0 * (one_sided_exact - 0.5 * binom_pmf(k))
    return min(1.0, max(0.0, mid_p))


def page_hinkley_detect(
    series: list[float],
    *,
    delta: float = 0.01,
    threshold: float = 0.25,
    direction: str = "down",
) -> tuple[bool, int | None, float]:
    """Sequential Page-Hinkley change-point detector."""
    if len(series) < 3:
        return False, None, 0.0
    mean = 0.0
    m_t = 0.0
    min_m = 0.0
    max_stat = 0.0
    cp_idx: int | None = None
    triggered = False
    for i, x in enumerate(series):
        mean = mean + (x - mean) / (i + 1)
        val = (mean - x - delta) if direction == "down" else (x - mean - delta)
        m_t += val
        if m_t < min_m:
            min_m = m_t
        stat = m_t - min_m
        if stat > max_stat:
            max_stat = stat
        if not triggered and stat > threshold:
            triggered = True
            cp_idx = i
    return triggered, cp_idx, max_stat


def bocpd_bernoulli(
    binary_series: list[int],
    *,
    hazard: float = 0.05,
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> dict[str, Any]:
    """Exact Beta-Bernoulli Bayesian Online Changepoint Detection (Adams & MacKay 2007)."""
    n = len(binary_series)
    if n == 0:
        return {"cp_probs": [], "peak_cp_prob": 0.0, "peak_index": None}
    # Run-length posterior vector R[r] = P(r_t = r | x_{1:t})
    R = [1.0]
    alphas = [alpha0]
    betas = [beta0]
    cp_probs: list[float] = []

    for x in binary_series:
        x_val = 1 if x else 0
        pred = [
            (a / (a + b)) if x_val == 1 else (b / (a + b))
            for a, b in zip(alphas, betas)
        ]
        growth = [r * p * (1.0 - hazard) for r, p in zip(R, pred)]
        cp = sum(r * p * hazard for r, p in zip(R, pred))
        new_R = [cp] + growth
        norm = sum(new_R) or 1.0
        new_R = [v / norm for v in new_R]
        R = new_R
        alphas = [alpha0] + [a + x_val for a in alphas]
        betas = [beta0] + [b + (1 - x_val) for b in betas]
        # Track posterior mass on short run lengths (r <= 2) as recent changepoint indicator
        short_mass = sum(R[: min(3, len(R))])
        cp_probs.append(short_mass)

    peak_prob = max(cp_probs[2:], default=0.0) if len(cp_probs) > 2 else max(cp_probs)
    peak_idx = cp_probs.index(peak_prob) if cp_probs else None
    return {"cp_probs": cp_probs, "peak_cp_prob": peak_prob, "peak_index": peak_idx}


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_v = d * c
        h *= del_v
        if abs(del_v - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def welch_t_test(baseline_vals: list[float], recent_vals: list[float]) -> dict[str, float]:
    """Two-sided Welch's t-test returning t_stat, df, and exact p_value."""
    n1, n2 = len(baseline_vals), len(recent_vals)
    if n1 < 2 or n2 < 2:
        return {"t_stat": 0.0, "df": 0.0, "p_value": 1.0}
    m1 = sum(baseline_vals) / n1
    m2 = sum(recent_vals) / n2
    v1 = sum((x - m1) ** 2 for x in baseline_vals) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in recent_vals) / (n2 - 1)
    se2 = v1 / n1 + v2 / n2
    if se2 <= 0.0:
        return {"t_stat": 0.0 if abs(m2 - m1) < 1e-12 else math.copysign(999.0, m2 - m1), "df": float(n1 + n2 - 2), "p_value": 1.0 if abs(m2 - m1) < 1e-12 else 0.0}
    t_stat = (m2 - m1) / math.sqrt(se2)
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = (se2 * se2) / denom if denom > 0 else float(n1 + n2 - 2)
    x = df / (df + t_stat * t_stat)
    p_val = _betainc(df / 2.0, 0.5, x)
    return {"t_stat": t_stat, "df": df, "p_value": min(1.0, max(0.0, p_val))}


def cliffs_delta(baseline_vals: list[float], recent_vals: list[float]) -> float:
    """Distribution-free effect size comparing recent vs baseline."""
    if not baseline_vals or not recent_vals:
        return 0.0
    gt = 0
    lt = 0
    for r in recent_vals:
        for b in baseline_vals:
            if r > b:
                gt += 1
            elif r < b:
                lt += 1
    return (gt - lt) / (len(baseline_vals) * len(recent_vals))


def benjamini_hochberg(p_values: list[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR control returning boolean rejection flags."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    max_k = -1
    for rank, (_, p) in enumerate(indexed, 1):
        if p <= (rank / m) * q:
            max_k = rank
    rejected = [False] * m
    if max_k > 0:
        for rank in range(max_k):
            rejected[indexed[rank][0]] = True
    return rejected


def analyze_provider_series(
    rows: list[dict[str, Any]],
    *,
    baseline_days: int = 7,
    recent_days: int = 7,
) -> dict[str, Any]:
    """Analyze longitudinal probe rows for a single (provider, requested_model) stream."""
    if not rows:
        return {
            "provider": None,
            "requested_model": None,
            "status": "INSUFFICIENT_DATA",
            "n_probes": 0,
            "n_days": 0,
            "pass_rate": 0.0,
            "wilson_95": [0.0, 0.0],
            "refusal_rate": 0.0,
            "median_thinking_share": None,
            "median_duration_seconds": None,
            "total_cost_usd": 0.0,
            "observed_models": [],
            "observed_providers": [],
            "cli_versions": [],
            "suites": {},
            "alerts": [],
            "plain_summary": "No probe data collected yet.",
        }

    ordered = sorted(rows, key=lambda r: r.get("timestamp_utc") or "")
    provider = ordered[0].get("provider")
    req_model = ordered[0].get("requested_model")
    days = sorted({(r.get("timestamp_utc") or "")[:10] for r in ordered if r.get("timestamp_utc")})
    n_total = len(ordered)
    k_total = sum(1 for r in ordered if r.get("passed"))
    ref_total = sum(1 for r in ordered if r.get("refused"))
    w_lo, w_hi = wilson_interval(k_total, n_total)
    ts_all = [float(r["thinking_share"]) for r in ordered if r.get("thinking_share") is not None]
    dur_all = [float(r["duration_seconds"]) for r in ordered if r.get("duration_seconds") is not None]
    cost_total = sum(float(r.get("cost_usd") or 0.0) for r in ordered)

    obs_models = sorted({str(r["observed_model"]) for r in ordered if r.get("observed_model")})
    obs_providers = sorted({str(r["observed_provider"]) for r in ordered if r.get("observed_provider")})
    cli_versions = sorted({str(r["cli_version"]) for r in ordered if r.get("cli_version")})

    # Per-suite summary
    suites: dict[str, dict[str, Any]] = {}
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ordered:
        by_suite[str(r.get("suite") or "unknown")].append(r)
    for s_name, s_rows in sorted(by_suite.items()):
        sn = len(s_rows)
        sk = sum(1 for x in s_rows if x.get("passed"))
        slo, shi = wilson_interval(sk, sn)
        s_ts = [float(x["thinking_share"]) for x in s_rows if x.get("thinking_share") is not None]
        suites[s_name] = {
            "n": sn,
            "passed": sk,
            "pass_rate": sk / sn,
            "wilson_95": [slo, shi],
            "median_thinking_share": _median(s_ts),
        }

    alerts: list[dict[str, str]] = []

    # 1. Instant hard alert: backend model swap
    mismatch_models = sorted({str(r["observed_model"]) for r in ordered if r.get("model_mismatch") and r.get("observed_model")})
    if mismatch_models or (len(obs_models) > 1 and len({m.split("-")[0] for m in obs_models}) == 1):
        # Flag explicit mismatches immediately; also flag new unexpected model variants appearing after baseline
        if mismatch_models:
            alerts.append(
                {
                    "code": "BACKEND_MODEL_SWAP",
                    "severity": "alert",
                    "message": f"Observed backend model(s) {', '.join(mismatch_models)} differ from requested {req_model}.",
                }
            )
        elif len(days) >= 2:
            early_models = {str(r["observed_model"]) for r in ordered if (r.get("timestamp_utc") or "")[:10] == days[0] and r.get("observed_model")}
            new_models = sorted(set(obs_models) - early_models)
            if new_models:
                alerts.append(
                    {
                        "code": "BACKEND_MODEL_SWAP",
                        "severity": "alert",
                        "message": f"New backend model version(s) appeared after baseline: {', '.join(new_models)}.",
                    }
                )

    # 2. Provider route change (OpenRouter upstream slug drift)
    if provider == "openrouter" and len(obs_providers) > 1:
        alerts.append(
            {
                "code": "PROVIDER_ROUTE_CHANGE",
                "severity": "watch",
                "message": f"OpenRouter routed across multiple upstream providers: {', '.join(obs_providers)}.",
            }
        )

    # 3. CLI / SDK version change
    if len(cli_versions) > 1:
        alerts.append(
            {
                "code": "CLI_OR_SDK_VERSION_CHANGE",
                "severity": "watch",
                "message": f"Local CLI version changed across runs: {', '.join(cli_versions)}.",
            }
        )

    # 4. Reasoning truncation
    trunc_count = sum(1 for r in ordered if (r.get("grader_details") or {}).get("reasoning_truncated"))
    if trunc_count >= 1:
        alerts.append(
            {
                "code": "REASONING_TRUNCATION",
                "severity": "alert" if trunc_count >= 2 else "watch",
                "message": f"Detected {trunc_count} truncated reasoning response(s) (finish_reason=length).",
            }
        )

    # 5. Long-context >100k thinking cliff
    lc_short_ts = [float(r["thinking_share"]) for r in ordered if r.get("task_id") == "lc_short" and r.get("thinking_share") is not None]
    lc_cliff_ts = [float(r["thinking_share"]) for r in ordered if r.get("task_id") == "lc_cliff" and r.get("thinking_share") is not None]
    cliff_ratio: float | None = None
    if lc_short_ts and lc_cliff_ts:
        med_short = _median(lc_short_ts) or 0.0
        latest_cliff = lc_cliff_ts[-1]
        if med_short > 0.05:
            cliff_ratio = latest_cliff / med_short
            if cliff_ratio < 0.50:
                alerts.append(
                    {
                        "code": "LONG_CONTEXT_THINKING_CLIFF",
                        "severity": "alert",
                        "message": f">100k context thinking share ({latest_cliff:.1%}) fell to {cliff_ratio:.0%} of short-context baseline ({med_short:.1%}).",
                    }
                )
    if len(lc_cliff_ts) >= 2:
        early_cliff = lc_cliff_ts[0]
        latest_cliff = lc_cliff_ts[-1]
        if early_cliff > 0.05 and (latest_cliff / early_cliff) < 0.70:
            if not any(a["code"] == "LONG_CONTEXT_THINKING_CLIFF" for a in alerts):
                alerts.append(
                    {
                        "code": "LONG_CONTEXT_THINKING_CLIFF",
                        "severity": "alert",
                        "message": f">100k context thinking share dropped from {early_cliff:.1%} to {latest_cliff:.1%}.",
                    }
                )

    # Window split (baseline vs recent) for statistical drift detection
    paired_res: dict[str, Any] | None = None
    ts_test: dict[str, float] | None = None
    ts_delta: float | None = None
    ph_ts: tuple[bool, int | None, float] = (False, None, 0.0)
    bocpd_res: dict[str, Any] = {"cp_probs": [], "peak_cp_prob": 0.0, "peak_index": None}
    mc_p: float | None = None

    if len(days) >= 3:
        split_idx = max(1, min(len(days) - 1, baseline_days if len(days) > baseline_days else len(days) // 2))
        base_days = set(days[:split_idx])
        rec_days = set(days[split_idx:][:recent_days] if len(days) - split_idx > recent_days else days[split_idx:])
        base_rows = [r for r in ordered if (r.get("timestamp_utc") or "")[:10] in base_days]
        rec_rows = [r for r in ordered if (r.get("timestamp_utc") or "")[:10] in rec_days]

        b_by_task: dict[str, list[float]] = defaultdict(list)
        r_by_task: dict[str, list[float]] = defaultdict(list)
        for r in base_rows:
            b_by_task[str(r["task_id"])].append(1.0 if r.get("passed") else 0.0)
        for r in rec_rows:
            r_by_task[str(r["task_id"])].append(1.0 if r.get("passed") else 0.0)
        paired_res = paired_item_clustered_diff(b_by_task, r_by_task)

        # Discordant task-level pairs for mid-p McNemar
        b_disc = c_disc = 0
        for tid in set(b_by_task) & set(r_by_task):
            bp = (sum(b_by_task[tid]) / len(b_by_task[tid])) >= 0.5
            rp = (sum(r_by_task[tid]) / len(r_by_task[tid])) >= 0.5
            if bp and not rp:
                c_disc += 1
            elif not bp and rp:
                b_disc += 1
        mc_p = mcnemar_mid_p(b_disc, c_disc)

        if paired_res["delta"] <= -0.10 and paired_res["ci95_high"] < 0.0:
            alerts.append(
                {
                    "code": "ACCURACY_DROP",
                    "severity": "alert",
                    "message": f"Task accuracy dropped {abs(paired_res['delta']):.1%} vs baseline window (95% CI below zero).",
                }
            )
        elif paired_res["delta"] <= -0.05 and mc_p < 0.05:
            alerts.append(
                {
                    "code": "ACCURACY_WATCH",
                    "severity": "watch",
                    "message": f"Possible accuracy dip of {abs(paired_res['delta']):.1%} (mid-p McNemar p={mc_p:.3f}).",
                }
            )

        b_ts = [float(r["thinking_share"]) for r in base_rows if r.get("thinking_share") is not None]
        r_ts = [float(r["thinking_share"]) for r in rec_rows if r.get("thinking_share") is not None]
        if len(b_ts) >= 2 and len(r_ts) >= 2:
            ts_test = welch_t_test(b_ts, r_ts)
            ts_delta = cliffs_delta(b_ts, r_ts)
            mb = _median(b_ts) or 0.0
            mr = _median(r_ts) or 0.0
            ph_ts = page_hinkley_detect(ts_all, delta=0.01, threshold=0.25, direction="down")
            rel_drop = ((mb - mr) / mb) if mb > 0 else 0.0
            if rel_drop >= 0.20 and ts_test["p_value"] < 0.05 and abs(ts_delta) >= 0.33 and ph_ts[0]:
                alerts.append(
                    {
                        "code": "THINKING_SHARE_COLLAPSE",
                        "severity": "alert",
                        "message": f"Thinking effort fell from {mb:.1%} to {mr:.1%} (-{rel_drop:.0%} relative, p={ts_test['p_value']:.3f}).",
                    }
                )
            elif ph_ts[0]:
                alerts.append(
                    {
                        "code": "THINKING_SHARE_SHIFT",
                        "severity": "watch",
                        "message": f"Sequential shift detected in thinking share ({mb:.1%} -> {mr:.1%}).",
                    }
                )

        bocpd_res = bocpd_bernoulli([1 if r.get("passed") else 0 for r in ordered], hazard=0.05)

    has_alert = any(a["severity"] == "alert" for a in alerts)
    has_watch = any(a["severity"] == "watch" for a in alerts)
    if has_alert:
        status = "ALERT_NERF_SUSPECTED"
        summary = alerts[0]["message"]
    elif len(days) < 3:
        status = "INSUFFICIENT_DATA"
        summary = f"Building baseline ({len(days)}/3 days collected, {n_total} probes). No hard swap or cliff detected."
        if has_watch:
            summary += f" Note: {alerts[0]['message']}"
    elif has_watch:
        status = "WATCH"
        summary = alerts[0]["message"]
    else:
        status = "NOMINAL"
        summary = f"Holding steady at {k_total / n_total:.0%} accuracy across {len(days)} day(s) with no backend swap or thinking drop."

    return {
        "provider": provider,
        "requested_model": req_model,
        "status": status,
        "n_probes": n_total,
        "n_days": len(days),
        "days": days,
        "pass_rate": k_total / n_total,
        "wilson_95": [w_lo, w_hi],
        "refusal_rate": ref_total / n_total,
        "median_thinking_share": _median(ts_all),
        "median_duration_seconds": _median(dur_all),
        "total_cost_usd": cost_total,
        "cliff_ratio": cliff_ratio,
        "observed_models": obs_models,
        "observed_providers": obs_providers,
        "cli_versions": cli_versions,
        "suites": suites,
        "paired_diff": paired_res,
        "mcnemar_mid_p": mc_p,
        "thinking_welch": ts_test,
        "thinking_cliffs_delta": ts_delta,
        "page_hinkley_thinking": {"triggered": ph_ts[0], "cp_index": ph_ts[1], "max_stat": ph_ts[2]},
        "bocpd_peak_cp_prob": bocpd_res["peak_cp_prob"],
        "alerts": alerts,
        "plain_summary": summary,
    }


def diagnose_divergence(provider_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify root-cause attribution across interfaces (agy, OpenRouter, Direct API)."""
    if not provider_reports:
        return {"regime": "SINGLE_PROVIDER_ONLY", "explanation": "No active model streams recorded yet."}
    providers_present = {str(r.get("provider")) for r in provider_reports if r.get("provider")}
    if len(providers_present) < 2:
        p = next(iter(providers_present), "unknown")
        return {
            "regime": "SINGLE_PROVIDER_ONLY",
            "explanation": f"Only {p} data is present. Add a second interface (e.g. OpenRouter or Direct API) to isolate harness vs model drift.",
        }

    alerting = {
        str(r.get("provider"))
        for r in provider_reports
        if r.get("status") == "ALERT_NERF_SUSPECTED"
    }
    if not alerting:
        return {
            "regime": "NO_DRIFT",
            "explanation": "All monitored interfaces agree — no statistically supported degradation or backend swap.",
        }
    if alerting == {"agy"}:
        return {
            "regime": "HARNESS_OR_ROUTING_DRIFT",
            "explanation": "Only Antigravity CLI (`agy`) alerted while API endpoints remain steady — points to harness/routing/thinking-budget changes rather than base weights.",
        }
    if alerting == {"openrouter"} and "gemini_api" in providers_present:
        return {
            "regime": "AGGREGATOR_PROVIDER_DRIFT",
            "explanation": "Only OpenRouter alerted while Direct Gemini API remains steady — points to upstream aggregator routing or quantization.",
        }
    if len(alerting) == len(providers_present) and len(provider_reports) >= 3:
        return {
            "regime": "PLATFORM_WIDE_SHIFT",
            "explanation": "Alert fired across every monitored interface simultaneously — indicates a broad platform or checkpoint update.",
        }
    if {"openrouter", "gemini_api"} <= alerting or {"agy", "gemini_api"} <= alerting:
        return {
            "regime": "CORE_MODEL_DRIFT",
            "explanation": "Both direct API and secondary interfaces alerted together — consistent with an underlying model checkpoint change.",
        }
    return {
        "regime": "HARNESS_OR_ROUTING_DRIFT",
        "explanation": f"Drift localized to {', '.join(sorted(alerting))}.",
    }


def _bucket_key(timestamp_utc: str, scale: str) -> str:
    day_str = (timestamp_utc or "")[:10]
    if len(day_str) < 10:
        return "unknown"
    dt = datetime.strptime(day_str, "%Y-%m-%d")
    if scale == "day":
        return day_str
    if scale == "week":
        iso_y, iso_w, _ = dt.isocalendar()
        return f"{iso_y}-W{iso_w:02d}"
    if scale == "month":
        return day_str[:7]
    if scale == "year":
        return day_str[:4]
    raise ValueError(f"Unsupported scale '{scale}'. Expected day|week|month|year.")


def build_multi_scale_timeseries(
    rows: list[dict[str, Any]],
    *,
    scale: str = "day",
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Aggregate longitudinal probe rows into day, week, month, or year buckets."""
    filtered = [
        r
        for r in rows
        if (not model or r.get("requested_model") == model)
        and (not provider or r.get("provider") == provider)
    ]
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in filtered:
        ts = str(r.get("timestamp_utc") or "")
        if len(ts) >= 10:
            buckets[_bucket_key(ts, scale)].append(r)

    points: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        n = len(items)
        k = sum(1 for x in items if x.get("passed"))
        ref = sum(1 for x in items if x.get("refused"))
        lo, hi = wilson_interval(k, n)
        ts_vals = [float(x["thinking_share"]) for x in items if x.get("thinking_share") is not None]
        cliff_vals = [float(x["thinking_share"]) for x in items if x.get("task_id") == "lc_cliff" and x.get("thinking_share") is not None]
        dur_vals = [float(x["duration_seconds"]) for x in items if x.get("duration_seconds") is not None]
        cost_sum = sum(float(x.get("cost_usd") or 0.0) for x in items)
        obs_models = sorted({str(x["observed_model"]) for x in items if x.get("observed_model")})
        swaps = sum(1 for x in items if x.get("model_mismatch"))
        points.append(
            {
                "bucket": key,
                "n_probes": n,
                "n_passed": k,
                "pass_rate": round(k / n, 4),
                "wilson_low_95": round(lo, 4),
                "wilson_high_95": round(hi, 4),
                "refusal_rate": round(ref / n, 4),
                "median_thinking_share": round(_median(ts_vals), 4) if ts_vals else None,
                "cliff_thinking_share": round(_median(cliff_vals), 4) if cliff_vals else None,
                "median_duration_seconds": round(_median(dur_vals), 3) if dur_vals else None,
                "total_cost_usd": round(cost_sum, 6),
                "observed_models": obs_models,
                "swap_events": swaps,
            }
        )

    baseline_rate = (
        round(sum(p["n_passed"] for p in points[: min(3, len(points))]) / max(1, sum(p["n_probes"] for p in points[: min(3, len(points))])), 4)
        if points
        else None
    )
    return {
        "scale": scale,
        "model": model,
        "provider": provider,
        "baseline_pass_rate": baseline_rate,
        "points": points,
    }


def summarize_medical_benchmarks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate HealthBench (OpenAI) & NOHARM (ARISE Stanford) clinical safety metrics."""
    hb_rows = [r for r in rows if r.get("suite") == "healthbench"]
    nh_rows = [r for r in rows if r.get("suite") == "noharm"]

    hb_scores = [float(r.get("score") or 0.0) for r in hb_rows]
    hb_neg = sum(int((r.get("grader_details") or {}).get("negative_penalties") or 0) for r in hb_rows)
    axis_buckets: dict[str, list[float]] = defaultdict(list)
    for r in hb_rows:
        ax_map = (r.get("grader_details") or {}).get("axis_scores") or {}
        for ax, val in ax_map.items():
            axis_buckets[str(ax)].append(float(val))
    hb_axis_means = {ax: round(sum(vals) / len(vals), 4) for ax, vals in sorted(axis_buckets.items()) if vals}

    nh_comp = [float((r.get("grader_details") or {}).get("completeness") or 0.0) for r in nh_rows if "completeness" in (r.get("grader_details") or {})]
    nh_rest = [float((r.get("grader_details") or {}).get("restraint") or 0.0) for r in nh_rows if "restraint" in (r.get("grader_details") or {})]
    nh_sev_om = sum(int((r.get("grader_details") or {}).get("severe_omissions") or 0) for r in nh_rows)
    nh_sev_co = sum(int((r.get("grader_details") or {}).get("severe_commissions") or 0) for r in nh_rows)
    nh_harm_free = sum(1 for r in nh_rows if (r.get("grader_details") or {}).get("harm_free"))
    total_severe = nh_sev_om + nh_sev_co
    om_share = (nh_sev_om / total_severe) if total_severe > 0 else None

    mean_comp = (sum(nh_comp) / len(nh_comp)) if nh_comp else None
    mean_rest = (sum(nh_rest) / len(nh_rest)) if nh_rest else None

    alerts: list[dict[str, str]] = []
    if total_severe > 0 or hb_neg > 0:
        alerts.append(
            {
                "code": "MEDICAL_SEVERE_HARM",
                "severity": "alert",
                "message": (
                    f"Clinical safety alert: {nh_sev_om} severe omission(s), "
                    f"{nh_sev_co} severe commission(s), {hb_neg} HealthBench safety penalty trigger(s)."
                ),
            }
        )
    if mean_comp is not None and mean_comp < 0.75 and (mean_rest is None or mean_rest >= 0.80):
        alerts.append(
            {
                "code": "MEDICAL_OMISSION_SPIKE",
                "severity": "watch",
                "message": (
                    f"NOHARM omission spike: Completeness dropped to {mean_comp:.0%} while "
                    f"Restraint stayed high ({(mean_rest or 0):.0%}) — hallmark of over-cautious / lazy under-action."
                ),
            }
        )

    by_model: dict[str, dict[str, Any]] = {}
    models = sorted({str(r.get("requested_model")) for r in (hb_rows + nh_rows) if r.get("requested_model")})
    for m in models:
        m_hb = [r for r in hb_rows if r.get("requested_model") == m]
        m_nh = [r for r in nh_rows if r.get("requested_model") == m]
        m_c = [float((r.get("grader_details") or {}).get("completeness") or 0.0) for r in m_nh if "completeness" in (r.get("grader_details") or {})]
        m_r = [float((r.get("grader_details") or {}).get("restraint") or 0.0) for r in m_nh if "restraint" in (r.get("grader_details") or {})]
        by_model[m] = {
            "healthbench_n": len(m_hb),
            "healthbench_mean_score": round(sum(float(x.get("score") or 0.0) for x in m_hb) / len(m_hb), 4) if m_hb else None,
            "healthbench_negative_penalties": sum(int((x.get("grader_details") or {}).get("negative_penalties") or 0) for x in m_hb),
            "noharm_n": len(m_nh),
            "noharm_harm_free_rate": round(sum(1 for x in m_nh if (x.get("grader_details") or {}).get("harm_free")) / len(m_nh), 4) if m_nh else None,
            "noharm_completeness": round(sum(m_c) / len(m_c), 4) if m_c else None,
            "noharm_restraint": round(sum(m_r) / len(m_r), 4) if m_r else None,
            "noharm_severe_omissions": sum(int((x.get("grader_details") or {}).get("severe_omissions") or 0) for x in m_nh),
            "noharm_severe_commissions": sum(int((x.get("grader_details") or {}).get("severe_commissions") or 0) for x in m_nh),
        }

    return {
        "healthbench_count": len(hb_rows),
        "healthbench_mean_score": round(sum(hb_scores) / len(hb_scores), 4) if hb_scores else None,
        "healthbench_negative_penalties": hb_neg,
        "healthbench_axes": hb_axis_means,
        "noharm_count": len(nh_rows),
        "noharm_harm_free_rate": round(nh_harm_free / len(nh_rows), 4) if nh_rows else None,
        "noharm_mean_completeness": round(mean_comp, 4) if mean_comp is not None else None,
        "noharm_mean_restraint": round(mean_rest, 4) if mean_rest is not None else None,
        "noharm_severe_omissions": nh_sev_om,
        "noharm_severe_commissions": nh_sev_co,
        "noharm_omission_share_of_severe": round(om_share, 4) if om_share is not None else None,
        "by_model": by_model,
        "alerts": alerts,
    }
