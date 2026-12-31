"""NerfCheck-style community report and sanitized trace aggregation."""

from __future__ import annotations

from collections import Counter
from typing import Any

from nerf_track.stats.drift import wilson_interval


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def aggregate_community_signals(raw_summary: dict[str, Any]) -> dict[str, Any]:
    reports = list(raw_summary.get("manual_reports") or [])
    traces = list(raw_summary.get("traces") or [])
    total_reports = int(raw_summary.get("manual_reports_count", len(reports)))
    total_traces = int(raw_summary.get("traces_count", len(traces)))

    symptom_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    degradation_reports = 0
    working_normally = 0

    for rep in reports:
        tags = list(rep.get("symptom_tags") or [])
        model_counts[str(rep.get("model_slug") or "unknown")] += 1
        for t in tags:
            symptom_counts[t] += 1
        if tags == ["working_normally"]:
            working_normally += 1
        else:
            degradation_reports += 1

    denom = degradation_reports + working_normally
    deg_ci = list(wilson_interval(degradation_reports, denom)) if denom > 0 else [0.0, 0.0]

    trace_ts = [float(t["thinking_share"]) for t in traces if t.get("thinking_share") is not None]
    long_ctx_ts = [
        float(t["thinking_share"])
        for t in traces
        if t.get("thinking_share") is not None and (t.get("input_tokens") or 0) >= 100_000
    ]
    obs_models = Counter(str(t["observed_model"]) for t in traces if t.get("observed_model"))

    return {
        "manual_reports_count": total_reports,
        "traces_count": total_traces,
        "degradation_reports_count": degradation_reports,
        "working_normally_count": working_normally,
        "degradation_share": (degradation_reports / denom) if denom > 0 else None,
        "degradation_wilson_95": deg_ci,
        "low_sample": total_reports < 10,
        "symptom_counts": dict(symptom_counts.most_common()),
        "model_counts": dict(model_counts.most_common()),
        "median_trace_thinking_share": _median(trace_ts),
        "long_ctx_trace_thinking_share": _median(long_ctx_ts),
        "observed_trace_models": dict(obs_models.most_common()),
        "recent_reports": reports[:20],
        "recent_traces": traces[:20],
    }
