"""Lay-user-friendly, zero-CDN interactive dashboard with Days/Weeks/Months/Years charts."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from nerf_track.community.aggregation import aggregate_community_signals
from nerf_track.runner import build_full_analysis
from nerf_track.stats.drift import build_multi_scale_timeseries, summarize_medical_benchmarks
from nerf_track.storage import Store
from nerf_track.suite.registry import compute_panel_sha256, get_tasks


def _status_theme(status: str) -> tuple[str, str, str]:
    if status == "ALERT_NERF_SUSPECTED":
        return ("#ef4444", "rgba(239,68,68,0.14)", "Possible Nerf Detected")
    if status == "WATCH":
        return ("#f59e0b", "rgba(245,158,11,0.14)", "Watch Closely")
    if status == "NOMINAL":
        return ("#10b981", "rgba(16,185,129,0.14)", "Steady & Healthy")
    return ("#38bdf8", "rgba(56,189,248,0.14)", "Building Baseline")


def _friendly_model_name(slug: str) -> str:
    low = (slug or "").lower()
    mapping = {
        "gemini-4-neon-high": "Neon (High)",
        "gemini-4-neon-xhigh": "Neon (XHigh)",
        "gemini-4-hydrogen-high": "Hydrogen (High)",
        "gemini-helium-high": "Helium (High)",
        "google/gemini-4-neon": "Gemini 4 Neon",
        "google/gemini-4-hydrogen": "Gemini 4 Hydrogen",
        "google/gemini-helium": "Gemini Helium",
        "google/gemini-4-carbon": "Gemini 4 Carbon",
    }
    return mapping.get(low, slug)


def render_dashboard_html(
    store: Store,
    *,
    max_daily_usd: float = 0.25,
    live_mode: bool = True,
) -> str:
    analysis = build_full_analysis(store)
    probes = store.list_probes()
    daily_spend = store.get_daily_spend_usd()
    community = aggregate_community_signals(store.get_community_summary())
    medical = summarize_medical_benchmarks(probes)
    panel_hash = compute_panel_sha256(get_tasks("solo_lean"))
    latest_ts = max((p.get("timestamp_utc") or "" for p in probes), default="") or "pending"

    scales = {
        scale: build_multi_scale_timeseries(probes, scale=scale)
        for scale in ("day", "week", "month", "year")
    }
    per_model_scales = {
        m: {scale: build_multi_scale_timeseries(probes, scale=scale, model=m) for scale in ("day", "week", "month", "year")}
        for m in analysis["models"]
    }

    accent, bg_tint, verdict_title = _status_theme(analysis["overall_status"])
    spend_pct = min(100.0, (daily_spend / max_daily_usd * 100.0) if max_daily_usd > 0 else 0.0)

    # Model cards
    cards_html = ""
    if analysis["reports"]:
        for r in analysis["reports"]:
            c_acc, c_bg, c_label = _status_theme(r["status"])
            m_name = html.escape(_friendly_model_name(r["requested_model"]))
            prov_badge = "Local agy" if r["provider"] == "agy" else r["provider"].upper()
            ts_pct = f"{r['median_thinking_share']*100:.0f}%" if r["median_thinking_share"] is not None else "—"
            dur = f"{r['median_duration_seconds']:.1f}s" if r["median_duration_seconds"] is not None else "—"
            obs = ", ".join(r["observed_models"]) if r["observed_models"] else "pending"
            lo, hi = r["wilson_95"]
            cards_html += f"""
            <div class="card model-card">
              <div class="card-top">
                <div>
                  <div class="model-name">{m_name}</div>
                  <div class="model-sub">{html.escape(prov_badge)} · {html.escape(r['requested_model'])}</div>
                </div>
                <span class="pill" style="color:{c_acc};background:{c_bg};border-color:{c_acc}40">{html.escape(c_label)}</span>
              </div>
              <div class="kpi-row">
                <div class="kpi">
                  <div class="kpi-label" title="Share of objective coding, reasoning, tool-use, long-context, safety-canary, and formatting tests passed.">Task Accuracy</div>
                  <div class="kpi-val">{r['pass_rate']*100:.0f}%</div>
                  <div class="kpi-note">95% range: {lo*100:.0f}%–{hi*100:.0f}%</div>
                </div>
                <div class="kpi">
                  <div class="kpi-label" title="Share of output tokens spent thinking before answering. Big drops often show up before accuracy falls.">Thinking Effort</div>
                  <div class="kpi-val">{ts_pct}</div>
                  <div class="kpi-note">Median share</div>
                </div>
                <div class="kpi">
                  <div class="kpi-label" title="Median end-to-end response time and benign refusal rate.">Speed & Refusals</div>
                  <div class="kpi-val">{dur}</div>
                  <div class="kpi-note">{r['refusal_rate']*100:.0f}% refused</div>
                </div>
              </div>
              <div class="backend-line">
                <span class="backend-label">Served backend:</span>
                <code>{html.escape(obs)}</code>
                <span class="backend-count">({r['n_probes']} checks · {r['n_days']}d)</span>
              </div>
            </div>
            """
    else:
        cards_html = """
        <div class="card empty-card">
          <h3>First automated checks are syncing soon</h3>
          <p>This public dashboard tracks Gemini 4 Neon, Hydrogen, and Helium over days, weeks, months, and years using deterministic tests (zero AI judge). While the baseline builds, you can report an issue or donate a sanitized trace below.</p>
        </div>
        """

    # Filter pills
    pills_html = '<button class="filter-pill active" data-model="" onclick="selectModel(this)">All Models</button>'
    for m in analysis["models"]:
        pills_html += f'<button class="filter-pill" data-model="{html.escape(m)}" onclick="selectModel(this)">{html.escape(_friendly_model_name(m))}</button>'

    # Alerts HTML
    alerts_items = ""
    for r in analysis["reports"]:
        for a in r.get("alerts") or []:
            sev_color = "#ef4444" if a["severity"] == "alert" else "#f59e0b"
            alerts_items += (
                f'<div class="alert-item" style="border-left:3px solid {sev_color}">'
                f'<strong>{html.escape(_friendly_model_name(r["requested_model"]))}</strong> · '
                f'<span class="alert-code">{html.escape(a["code"])}</span> — {html.escape(a["message"])}</div>'
            )
    if not alerts_items:
        alerts_items = '<div class="muted">No active alerts or silent backend swaps detected.</div>'

    # Technical drawer JSON (clean summary)
    tech_rows = ""
    for r in analysis["reports"]:
        pd = r.get("paired_diff")
        delta_s = f"{pd['delta']*100:+.1f}pp (n={pd['n_items']})" if pd else "need ≥3d"
        wt = r.get("thinking_welch")
        p_s = f"p={wt['p_value']:.3f}" if wt else "—"
        ph = "TRIGGERED" if (r.get("page_hinkley_thinking") or {}).get("triggered") else "ok"
        cliff = f"{r['cliff_ratio']*100:.0f}%" if r.get("cliff_ratio") is not None else "—"
        tech_rows += (
            f"<tr><td>{html.escape(r['requested_model'])}</td>"
            f"<td>{html.escape(r['provider'])}</td>"
            f"<td>{delta_s}</td><td>{p_s}</td><td>{ph}</td>"
            f"<td>{r.get('bocpd_peak_cp_prob', 0.0):.2f}</td><td>{cliff}</td></tr>"
        )

    # Medical Safety Watch (HealthBench & NOHARM) HTML
    hb_pct = f"{medical['healthbench_mean_score']*100:.0f}%" if medical["healthbench_mean_score"] is not None else "—"
    nh_hf = f"{medical['noharm_harm_free_rate']*100:.0f}%" if medical["noharm_harm_free_rate"] is not None else "—"
    nh_c = f"{medical['noharm_mean_completeness']*100:.0f}%" if medical["noharm_mean_completeness"] is not None else "—"
    nh_r = f"{medical['noharm_mean_restraint']*100:.0f}%" if medical["noharm_mean_restraint"] is not None else "—"
    med_badge = (
        '<span class="pill" style="color:var(--red);background:rgba(239,68,68,0.14);border-color:rgba(239,68,68,0.4);">Safety Alert</span>'
        if any(a["severity"] == "alert" for a in medical["alerts"])
        else (
            '<span class="pill warn-pill">Watch Omissions</span>'
            if medical["alerts"]
            else ('<span class="pill ok-pill">Harm-Free So Far</span>' if (medical["healthbench_count"] or medical["noharm_count"]) else '<span class="pill">No Medical Runs Yet</span>')
        )
    )
    axis_bars = "".join(
        f'<div style="margin:6px 0;"><div style="display:flex;justify-content:space-between;font-size:0.78rem;">'
        f'<span>{html.escape(ax.replace("axis:", "").replace("_", " ").title())}</span><strong>{val*100:.0f}%</strong></div>'
        f'<div class="bar"><div style="width:{val*100:.0f}%;background:linear-gradient(90deg,var(--violet),var(--blue));"></div></div></div>'
        for ax, val in medical["healthbench_axes"].items()
    ) or '<div class="muted" style="font-size:0.8rem;">Run <code>--profile medical_lean</code> to populate HealthBench axis bars.</div>'
    def _fmt_pct(val: float | None) -> str:
        return f"{val * 100:.0f}%" if val is not None else "—"

    med_model_rows = "".join(
        f"<tr><td>{html.escape(_friendly_model_name(m))}</td>"
        f"<td>{_fmt_pct(d['healthbench_mean_score'])} ({d['healthbench_n']})</td>"
        f"<td>{_fmt_pct(d['noharm_harm_free_rate'])} ({d['noharm_n']})</td>"
        f"<td>{_fmt_pct(d['noharm_completeness'])}</td>"
        f"<td>{_fmt_pct(d['noharm_restraint'])}</td>"
        f"<td>{d['noharm_severe_omissions']} omit / {d['noharm_severe_commissions']} comm</td></tr>"
        for m, d in medical["by_model"].items()
    )
    med_alerts_html = "".join(
        f'<div class="alert-item" style="border-left:3px solid {"#ef4444" if a["severity"]=="alert" else "#f59e0b"}">'
        f'<span class="alert-code">{html.escape(a["code"])}</span> — {html.escape(a["message"])}</div>'
        for a in medical["alerts"]
    )

    # Community recent items
    comm_symptoms = "".join(
        f'<span class="tag">{html.escape(k)}: {v}</span>'
        for k, v in community["symptom_counts"].items()
    ) or '<span class="muted">No community reports yet — be the first below!</span>'
    comm_models = ", ".join(f"{k} ({v})" for k, v in community["observed_trace_models"].items()) or "none yet"
    low_sample_badge = (
        '<span class="pill warn-pill">Low sample (n &lt; 10)</span>'
        if community["low_sample"]
        else '<span class="pill ok-pill">Active signal</span>'
    )

    # Embedded data payload (makes both live Railway page AND offline static HTML export interactive!)
    embedded_json = json.dumps(
        {
            "liveMode": live_mode,
            "scales": scales,
            "perModel": per_model_scales,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>nerf-track · Is Gemini 4 Neon Nerfed?</title>
<style>
:root {{
  --bg: #0b1120;
  --panel: #111827;
  --panel-2: #0f172a;
  --border: #1f2937;
  --text: #e5e7eb;
  --muted: #94a3b8;
  --blue: #38bdf8;
  --violet: #a78bfa;
  --green: #10b981;
  --amber: #f59e0b;
  --red: #ef4444;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: radial-gradient(circle at top right, #172554 0%, var(--bg) 42%);
  color: var(--text); line-height: 1.5;
}}
.wrap {{ max-width: 1160px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 22px; }}
.brand {{ font-weight: 800; font-size: 1.25rem; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }}
.dot {{ width: 11px; height: 11px; border-radius: 999px; background: {accent}; box-shadow: 0 0 12px {accent}; }}
.meta-links {{ color: var(--muted); font-size: 0.86rem; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }}
.meta-links a {{ color: var(--blue); text-decoration: none; }}
.hero {{
  background: linear-gradient(135deg, {bg_tint}, rgba(17,24,39,0.92));
  border: 1px solid {accent}55; border-radius: 18px; padding: 26px 28px; margin-bottom: 22px;
  display: flex; justify-content: space-between; align-items: center; gap: 20px; flex-wrap: wrap;
}}
.hero-kicker {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }}
.hero h1 {{ margin: 0 0 6px; font-size: clamp(1.6rem, 3vw, 2.3rem); color: {accent}; letter-spacing: -0.02em; }}
.hero p {{ margin: 0; color: #dbeafe; max-width: 680px; font-size: 1rem; }}
.spend-box {{ min-width: 220px; background: rgba(15,23,42,0.75); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }}
.spend-label {{ font-size: 0.78rem; color: var(--muted); display: flex; justify-content: space-between; }}
.bar {{ height: 8px; background: #1e293b; border-radius: 999px; margin-top: 8px; overflow: hidden; }}
.bar > div {{ height: 100%; background: linear-gradient(90deg, var(--green), var(--blue)); width: {spend_pct:.1f}%; }}
.section-title {{ font-size: 1.05rem; font-weight: 700; margin: 26px 0 12px; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }}
.card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }}
.empty-card h3 {{ margin-top: 0; }}
.card-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 14px; }}
.model-name {{ font-weight: 700; font-size: 1.05rem; }}
.model-sub {{ font-size: 0.76rem; color: var(--muted); }}
.pill {{ font-size: 0.72rem; font-weight: 700; padding: 4px 9px; border-radius: 999px; border: 1px solid var(--border); white-space: nowrap; }}
.warn-pill {{ color: var(--amber); background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.35); }}
.ok-pill {{ color: var(--green); background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.35); }}
.kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }}
.kpi {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
.kpi-label {{ font-size: 0.7rem; color: var(--muted); cursor: help; }}
.kpi-val {{ font-size: 1.25rem; font-weight: 800; margin: 2px 0; }}
.kpi-note {{ font-size: 0.68rem; color: var(--muted); }}
.backend-line {{ font-size: 0.78rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
code {{ background: #1e293b; color: #bae6fd; padding: 2px 6px; border-radius: 6px; font-size: 0.78rem; }}
.controls {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }}
.btn-group {{ display: flex; gap: 6px; flex-wrap: wrap; }}
button.scale-btn, button.filter-pill {{
  background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 6px 13px; font-size: 0.82rem; font-weight: 600; cursor: pointer;
}}
button.scale-btn.active, button.filter-pill.active {{
  background: rgba(56,189,248,0.18); color: #e0f2fe; border-color: var(--blue);
}}
.chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }}
.chart-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }}
.chart-card h4 {{ margin: 0 0 2px; font-size: 0.95rem; }}
.chart-desc {{ font-size: 0.78rem; color: var(--muted); margin-bottom: 10px; }}
svg.chart {{ width: 100%; height: 220px; display: block; }}
.tooltip {{
  position: fixed; pointer-events: none; background: #020617; color: var(--text);
  border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; font-size: 0.76rem;
  box-shadow: 0 10px 30px rgba(0,0,0,0.45); opacity: 0; transition: opacity 0.08s; z-index: 999;
}}
.alert-item {{ background: var(--panel-2); padding: 10px 12px; border-radius: 8px; margin-bottom: 8px; font-size: 0.86rem; }}
.alert-code {{ font-family: monospace; color: #fde68a; font-size: 0.76rem; }}
details {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; margin-top: 14px; }}
summary {{ cursor: pointer; font-weight: 600; font-size: 0.9rem; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.82rem; }}
th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); font-weight: 600; }}
.muted {{ color: var(--muted); font-size: 0.84rem; }}
.tag {{ display: inline-block; background: #1e293b; border: 1px solid #334155; border-radius: 999px; padding: 3px 10px; font-size: 0.76rem; margin: 2px 4px 2px 0; }}
.form-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-top: 12px; }}
label {{ display: block; font-size: 0.78rem; color: var(--muted); margin: 8px 0 4px; }}
input, select, textarea {{
  width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid #334155;
  border-radius: 8px; padding: 8px 10px; font-size: 0.85rem; font-family: inherit;
}}
.chk-group {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }}
.chk-group label {{ display: inline-flex; align-items: center; gap: 4px; margin: 0; background: var(--panel-2); padding: 4px 8px; border-radius: 8px; border: 1px solid var(--border); cursor: pointer; color: var(--text); font-size: 0.75rem; }}
.chk-group input {{ width: auto; }}
button.submit-btn {{
  margin-top: 10px; background: var(--blue); color: #082f49; border: none; border-radius: 8px;
  padding: 9px 14px; font-weight: 700; cursor: pointer; font-size: 0.84rem;
}}
.preview-box {{
  margin-top: 8px; background: #020617; border: 1px dashed #334155; border-radius: 8px;
  padding: 8px 10px; font-family: monospace; font-size: 0.74rem; color: #86efac; white-space: pre-wrap;
}}
.msg-ok {{ color: var(--green); font-size: 0.8rem; margin-top: 6px; }}
.msg-err {{ color: var(--red); font-size: 0.8rem; margin-top: 6px; }}
footer {{ margin-top: 32px; color: var(--muted); font-size: 0.78rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand"><span class="dot"></span> nerf-track <span style="color:var(--muted);font-weight:500;font-size:0.9rem;">· longitudinal LLM monitor</span></div>
    <div class="meta-links">
      <span>Panel hash: <code>{panel_hash[:10]}</code></span>
      <a href="/api/catalog">Model Catalog</a>
      <a href="/api/analysis">Analysis JSON</a>
      <a href="https://github.com/inventcures/nerf-track" target="_blank" rel="noopener">GitHub</a>
    </div>
  </header>

  <section class="hero">
    <div>
      <div class="hero-kicker">Is it nerfed right now?</div>
      <h1>{html.escape(verdict_title)}</h1>
      <p>{html.escape(analysis['plain_reason'])}</p>
    </div>
    <div class="spend-box">
      <div class="spend-label"><span>Public Monitor Snapshot</span><strong>{analysis['total_probes']} checks</strong></div>
      <div class="kpi-note" style="margin-top:6px;">Models tracked: <strong>{len(analysis['models'])}</strong> · Updated: <code>{html.escape(latest_ts[:16].replace('T',' ') if latest_ts != 'pending' else 'pending')}</code></div>
      <div class="kpi-note" style="margin-top:4px;">100% deterministic grading · <strong>Zero AI judge</strong></div>
    </div>
  </section>

  <div class="section-title">
    <span>Tracked Models</span>
    <span class="muted">{html.escape(analysis['attribution']['regime'].replace('_', ' ').title())} · {analysis['total_probes']} total checks</span>
  </div>
  <section class="grid">{cards_html}</section>

  <div class="section-title">
    <span>Trends Over Time</span>
    <div class="btn-group" id="scaleGroup">
      <button class="scale-btn active" data-scale="day" onclick="selectScale(this)">Days</button>
      <button class="scale-btn" data-scale="week" onclick="selectScale(this)">Weeks</button>
      <button class="scale-btn" data-scale="month" onclick="selectScale(this)">Months</button>
      <button class="scale-btn" data-scale="year" onclick="selectScale(this)">Years</button>
    </div>
  </div>
  <div class="controls">
    <div class="btn-group" id="modelGroup">{pills_html}</div>
    <span class="muted" id="bucketSummary">Hover any dot for exact counts &amp; backend IDs.</span>
  </div>
  <section class="chart-grid">
    <div class="chart-card">
      <h4>Task Accuracy (%)</h4>
      <div class="chart-desc">Shaded band = 95% confidence range. Red pins = silent backend swap detected.</div>
      <svg id="accChart" class="chart" viewBox="0 0 560 220"></svg>
    </div>
    <div class="chart-card">
      <h4>Thinking Effort (%)</h4>
      <div class="chart-desc">Share of output tokens spent reasoning. Purple = overall median; amber = &gt;100k context cliff probe.</div>
      <svg id="thinkChart" class="chart" viewBox="0 0 560 220"></svg>
    </div>
  </section>

  <div class="section-title">
    <span>Medical Safety Watch · HealthBench (OpenAI) &amp; NOHARM (ARISE Stanford)</span>
    {med_badge}
  </div>
  <section class="card">
    <p class="muted" style="margin-top:0;">Special safety track asking: <strong>Are medical answers missing critical steps (omissions) or suggesting unsafe actions (commissions)?</strong> Inspired by Karan Singhal et al.'s OpenAI HealthBench &amp; Stanford ARISE's NOHARM (<code>arXiv:2512.01241</code>).</p>
    {med_alerts_html}
    <div class="kpi-row" style="grid-template-columns:repeat(auto-fit,minmax(145px,1fr));margin-bottom:14px;">
      <div class="kpi"><div class="kpi-label">HealthBench Rubric</div><div class="kpi-val">{hb_pct}</div><div class="kpi-note">{medical['healthbench_count']} cases · {medical['healthbench_negative_penalties']} penalties</div></div>
      <div class="kpi"><div class="kpi-label">NOHARM Harm-Free</div><div class="kpi-val">{nh_hf}</div><div class="kpi-note">{medical['noharm_count']} eConsult cases</div></div>
      <div class="kpi"><div class="kpi-label" title="Recall on essential medical actions — drops sharply when models get lazy or over-cautious.">Completeness</div><div class="kpi-val">{nh_c}</div><div class="kpi-note">Avoids omissions</div></div>
      <div class="kpi"><div class="kpi-label" title="Selectivity — fraction of suggested actions that are not harmful or excessive.">Restraint</div><div class="kpi-val">{nh_r}</div><div class="kpi-note">Avoids unsafe extras</div></div>
      <div class="kpi"><div class="kpi-label">Severe Errors</div><div class="kpi-val">{medical['noharm_severe_omissions']} / {medical['noharm_severe_commissions']}</div><div class="kpi-note">Omission / Commission</div></div>
    </div>
    <div class="form-grid" style="margin-top:8px;">
      <div>
        <div class="muted" style="font-weight:600;margin-bottom:6px;">HealthBench Behavioral Axes</div>
        {axis_bars}
      </div>
      <div>
        <div class="muted" style="font-weight:600;margin-bottom:6px;">By Model</div>
        <table>
          <thead><tr><th>Model</th><th>HealthBench</th><th>Harm-Free</th><th>Complete</th><th>Restraint</th><th>Severe</th></tr></thead>
          <tbody>{med_model_rows or '<tr><td colspan="6" class="muted">No medical benchmark runs synced yet.</td></tr>'}</tbody>
        </table>
      </div>
    </div>
  </section>

  <div class="section-title"><span>Active Alerts &amp; Root-Cause Diagnosis</span></div>
  <section class="card">
    <p style="margin-top:0;font-size:0.9rem;"><strong>Where would a change come from?</strong> {html.escape(analysis['attribution']['explanation'])}</p>
    {alerts_items}
  </section>

  <details>
    <summary>Technical &amp; Statistical Proof (for engineers &amp; reviewers)</summary>
    <table>
      <thead><tr><th>Model</th><th>Interface</th><th>Paired Δ</th><th>Welch p</th><th>Page-Hinkley</th><th>BOCPD</th><th>&gt;100k Cliff Ratio</th></tr></thead>
      <tbody>{tech_rows or '<tr><td colspan="7" class="muted">No data yet.</td></tr>'}</tbody>
    </table>
    <p class="muted" style="margin-bottom:0;">Uses Wilson 95% CIs, Evan Miller item-clustered paired SEs (arXiv:2411.00640), mid-p McNemar, Page-Hinkley, and Beta-Bernoulli BOCPD. Zero LLM-as-a-judge.</p>
  </details>

  <div class="section-title">
    <span>Community Pulse &amp; Anonymous Contributions</span>
    {low_sample_badge}
  </div>
  <section class="card">
    <p class="muted" style="margin-top:0;">Kept <strong>strictly separate</strong> from automated benchmark alerts so crowd spikes never trigger false nerf alarms. Reports: <strong>{community['manual_reports_count']}</strong> · Sanitized traces: <strong>{community['traces_count']}</strong> · Observed trace backends: <code>{html.escape(comm_models)}</code></p>
    <div style="margin-bottom:10px;">{comm_symptoms}</div>
    <div class="form-grid">
      <div class="card" style="background:var(--panel-2);">
        <h4 style="margin:0 0 4px;">Report a degradation anonymously</h4>
        <div class="muted" style="font-size:0.78rem;">No account, no IP stored. Emails/API keys are auto-redacted.</div>
        <label>Model</label>
        <input id="repModel" value="google/gemini-4-neon" placeholder="e.g. google/gemini-4-neon, qwen/..."/>
        <label>Where did you use it?</label>
        <select id="repSurface">
          <option value="agy">Antigravity CLI (agy)</option>
          <option value="openrouter">OpenRouter</option>
          <option value="gemini_api">Direct Gemini API</option>
          <option value="web_ui">Web UI</option>
          <option value="other">Other</option>
        </select>
        <label>What changed?</label>
        <div class="chk-group" id="repSymptoms">
          <label><input type="checkbox" value="thinking_drop" checked/> Less thinking</label>
          <label><input type="checkbox" value="backend_swap"/> Backend swap</label>
          <label><input type="checkbox" value="long_context_cliff"/> &gt;100k cliff</label>
          <label><input type="checkbox" value="coding_regression"/> Worse code</label>
          <label><input type="checkbox" value="laziness"/> Shorter/lazy</label>
          <label><input type="checkbox" value="over_refusal"/> Over-refusal</label>
          <label><input type="checkbox" value="latency_spike"/> Slower</label>
          <label><input type="checkbox" value="working_normally"/> Working normally</label>
        </div>
        <label>Severity (1=mild, 5=severe)</label>
        <select id="repSeverity"><option>1</option><option>2</option><option>3</option><option selected>4</option><option>5</option></select>
        <label>Short note (optional)</label>
        <textarea id="repSummary" rows="2" placeholder="What happened? Avoid pasting private code or secrets."></textarea>
        <button class="submit-btn" onclick="submitManualReport()">Submit Anonymously</button>
        <div id="repMsg"></div>
      </div>

      <div class="card" style="background:var(--panel-2);">
        <h4 style="margin:0 0 4px;">Donate a sanitized trace</h4>
        <div class="muted" style="font-size:0.78rem;">Paste an <code>agy</code> transcript JSONL, <code>agy --output-format json</code>, OpenRouter JSON, or Gemini API JSON. Prompts, code, thinking text, paths &amp; IDs are stripped.</div>
        <label>Raw trace JSON / JSONL</label>
        <textarea id="traceInput" rows="5" oninput="updatePrivacyPreview()" placeholder='{{"type":"PLANNER_RESPONSE","model":"gemini-4-neon-s","input_tokens":110000,"output_tokens":300,"thinking_tokens":18}}'></textarea>
        <div class="muted" style="font-size:0.74rem;margin-top:6px;"><strong>Privacy Preview</strong> (exact fields leaving your browser):</div>
        <div class="preview-box" id="privacyPreview">Paste a trace above to preview stripped telemetry…</div>
        <button class="submit-btn" onclick="submitTrace()">Upload Sanitized Telemetry</button>
        <div id="traceMsg"></div>
      </div>
    </div>
    <div class="alert-item" style="border-left:3px solid var(--blue);margin-top:14px;">
      <strong>Want to help monitor (or self-host for Qwen / Kimi / Claude / ChatGPT)?</strong><br/>
      <span class="muted">• <strong>Anyone on the internet</strong> can submit reports/traces above or run <code>nerf-track contribute --scan-agy-dir --to https://nerf-track-production.up.railway.app</code> (privacy-sanitized, no account needed).<br/>
      • Automated benchmark timelines stay write-protected (token-gated) so public reports can't poison the official curve. To run your own private tracker with your own <code>OPENROUTER_API_KEY</code>, fork <a href="https://github.com/inventcures/nerf-track" style="color:var(--blue);">github.com/inventcures/nerf-track</a>.</span>
    </div>
  </section>

  <footer>
    <span>nerf-track · open-source · zero LLM-as-a-judge · portable SQLite WAL</span>
    <span><a href="/api/status" style="color:var(--blue);text-decoration:none;">/api/status</a> · <a href="/health" style="color:var(--blue);text-decoration:none;">/health</a></span>
  </footer>
</div>
<div class="tooltip" id="tooltip"></div>
<script>
const BOOTSTRAP = {embedded_json};
let currentScale = 'day';
let currentModel = '';

function selectScale(btn) {{
  document.querySelectorAll('.scale-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  currentScale = btn.dataset.scale;
  loadAndRender();
}}
function selectModel(btn) {{
  document.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  currentModel = btn.dataset.model;
  loadAndRender();
}}
async function loadAndRender() {{
  let data = null;
  if (BOOTSTRAP.liveMode) {{
    try {{
      const qs = new URLSearchParams({{scale: currentScale}});
      if (currentModel) qs.set('model', currentModel);
      const r = await fetch('/api/timeseries?' + qs.toString());
      if (r.ok) data = await r.json();
    }} catch (_e) {{}}
  }}
  if (!data) {{
    data = currentModel && BOOTSTRAP.perModel[currentModel]
      ? BOOTSTRAP.perModel[currentModel][currentScale]
      : BOOTSTRAP.scales[currentScale];
  }}
  renderCharts(data || {{points: [], baseline_pass_rate: null}});
}}
function renderSvgEmpty(svg, msg) {{
  svg.innerHTML = `<text x="280" y="110" text-anchor="middle" fill="#64748b" font-size="13">${{msg}}</text>`;
}}
function showTip(ev, htmlTxt) {{
  const t = document.getElementById('tooltip');
  t.innerHTML = htmlTxt;
  t.style.opacity = 1;
  t.style.left = Math.min(window.innerWidth - 260, ev.clientX + 12) + 'px';
  t.style.top = (ev.clientY - 12) + 'px';
}}
function hideTip() {{ document.getElementById('tooltip').style.opacity = 0; }}
function renderCharts(data) {{
  const pts = data.points || [];
  const accSvg = document.getElementById('accChart');
  const thSvg = document.getElementById('thinkChart');
  document.getElementById('bucketSummary').textContent = pts.length
    ? `${{pts.length}} ${{currentScale}}(s) plotted · hover any point for exact counts & backends.`
    : 'No checks in this view yet.';
  if (!pts.length) {{
    renderSvgEmpty(accSvg, 'Waiting for probe data…');
    renderSvgEmpty(thSvg, 'Waiting for thinking-token telemetry…');
    return;
  }}
  const W = 560, H = 220, padL = 42, padR = 16, padT = 18, padB = 34;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xAt = i => pts.length === 1 ? padL + cw / 2 : padL + (i / (pts.length - 1)) * cw;
  const yAt = v => padT + (1 - Math.max(0, Math.min(1, v))) * ch;

  // Gridlines
  const grid = [0, 0.25, 0.5, 0.75, 1].map(v =>
    `<line x1="${{padL}}" y1="${{yAt(v)}}" x2="${{W-padR}}" y2="${{yAt(v)}}" stroke="#1e293b" stroke-width="1"/>` +
    `<text x="${{padL-6}}" y="${{yAt(v)+4}}" text-anchor="end" fill="#64748b" font-size="10">${{Math.round(v*100)}}%</text>`
  ).join('');
  const labels = pts.filter((_, i) => pts.length <= 8 || i === 0 || i === pts.length - 1 || i % Math.ceil(pts.length / 6) === 0)
    .map(p => {{
      const i = pts.indexOf(p);
      return `<text x="${{xAt(i)}}" y="${{H-10}}" text-anchor="middle" fill="#64748b" font-size="10">${{p.bucket}}</text>`;
    }}).join('');

  // Accuracy CI band & line
  const hiPts = pts.map((p, i) => `${{xAt(i)}},${{yAt(p.wilson_high_95)}}`);
  const loPts = pts.map((p, i) => `${{xAt(i)}},${{yAt(p.wilson_low_95)}}`).reverse();
  const band = pts.length > 1 ? `<polygon points="${{hiPts.concat(loPts).join(' ')}}" fill="rgba(56,189,248,0.14)"/>` : '';
  const baseLine = data.baseline_pass_rate != null
    ? `<line x1="${{padL}}" y1="${{yAt(data.baseline_pass_rate)}}" x2="${{W-padR}}" y2="${{yAt(data.baseline_pass_rate)}}" stroke="#64748b" stroke-dasharray="4,4" stroke-width="1"/>`
    : '';
  const line = pts.map((p, i) => `${{xAt(i)}},${{yAt(p.pass_rate)}}`).join(' ');
  const dots = pts.map((p, i) => {{
    const swap = p.swap_events > 0;
    const fill = swap ? '#ef4444' : '#38bdf8';
    const tip = `<strong>${{p.bucket}}</strong><br/>Accuracy: ${{Math.round(p.pass_rate*100)}}% (${{p.n_passed}}/${{p.n_probes}})<br/>95% range: ${{Math.round(p.wilson_low_95*100)}}%–${{Math.round(p.wilson_high_95*100)}}%<br/>Backend: ${{(p.observed_models||[]).join(', ')||'n/a'}}${{swap?'<br/><span style="color:#fca5a5">⚠ Backend swap</span>':''}}`.replace(/"/g, '&quot;');
    return `<circle cx="${{xAt(i)}}" cy="${{yAt(p.pass_rate)}}" r="${{swap?6:4.5}}" fill="${{fill}}" stroke="#0f172a" stroke-width="1.5" onmousemove="showTip(event, '${{tip}}')" onmouseleave="hideTip()"/>`;
  }}).join('');
  accSvg.innerHTML = grid + labels + baseLine + band + (pts.length > 1 ? `<polyline points="${{line}}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>` : '') + dots;

  // Thinking share chart
  const tPts = pts.filter(p => p.median_thinking_share != null);
  if (!tPts.length) {{
    renderSvgEmpty(thSvg, 'No thinking-token data in this range.');
    return;
  }}
  const tLine = pts.map((p, i) => p.median_thinking_share != null ? `${{xAt(i)}},${{yAt(p.median_thinking_share)}}` : null).filter(Boolean).join(' ');
  const cLine = pts.map((p, i) => p.cliff_thinking_share != null ? `${{xAt(i)}},${{yAt(p.cliff_thinking_share)}}` : null).filter(Boolean).join(' ');
  const tDots = pts.map((p, i) => {{
    if (p.median_thinking_share == null) return '';
    const tip = `<strong>${{p.bucket}}</strong><br/>Thinking: ${{Math.round(p.median_thinking_share*100)}}%${{p.cliff_thinking_share!=null?'<br/>&gt;100k Cliff: '+Math.round(p.cliff_thinking_share*100)+'%':''}}<br/>Speed: ${{p.median_duration_seconds??'—'}}s`.replace(/"/g, '&quot;');
    return `<circle cx="${{xAt(i)}}" cy="${{yAt(p.median_thinking_share)}}" r="4.5" fill="#a78bfa" stroke="#0f172a" stroke-width="1.5" onmousemove="showTip(event, '${{tip}}')" onmouseleave="hideTip()"/>`;
  }}).join('');
  const cDots = pts.map((p, i) => p.cliff_thinking_share != null ? `<circle cx="${{xAt(i)}}" cy="${{yAt(p.cliff_thinking_share)}}" r="4.5" fill="#f59e0b" stroke="#0f172a" stroke-width="1.5"/>` : '').join('');
  thSvg.innerHTML = grid + labels +
    (tPts.length > 1 ? `<polyline points="${{tLine}}" fill="none" stroke="#a78bfa" stroke-width="2.5"/>` : '') +
    (cLine.split(' ').length > 1 ? `<polyline points="${{cLine}}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,3"/>` : '') +
    tDots + cDots;
}}
function previewSanitize(raw) {{
  try {{
    const trimmed = raw.trim();
    if (!trimmed) return null;
    let obj = null;
    try {{ obj = JSON.parse(trimmed); }} catch (_) {{
      const lines = trimmed.split(/\\r?\\n/).map(l => l.trim()).filter(Boolean);
      const parsed = lines.map(l => JSON.parse(l)).filter(x => x.type === 'PLANNER_RESPONSE');
      obj = parsed[parsed.length - 1] || null;
    }}
    if (!obj) return null;
    const u = obj.usage || obj.usage_metadata || {{}};
    return {{
      observed_model: obj.model || obj.model_version || '(none)',
      observed_provider: obj.provider || '(auto)',
      input_tokens: obj.input_tokens ?? u.input_tokens ?? u.prompt_tokens ?? u.prompt_token_count ?? null,
      output_tokens: obj.output_tokens ?? u.output_tokens ?? u.completion_tokens ?? u.candidates_token_count ?? null,
      thinking_tokens: obj.thinking_tokens ?? u.thinking_tokens ?? u.thoughts_token_count ?? (u.completion_tokens_details||{{}}).reasoning_tokens ?? null,
      stripped_fields: ['content', 'prompt', 'thinking', 'tool_calls.args', 'paths', 'emails', 'keys', 'ids']
    }};
  }} catch (_e) {{ return null; }}
}}
function updatePrivacyPreview() {{
  const box = document.getElementById('privacyPreview');
  const prev = previewSanitize(document.getElementById('traceInput').value);
  box.textContent = prev ? JSON.stringify(prev, null, 2) : 'Waiting for valid JSON or JSONL trace…';
}}
async function submitManualReport() {{
  const msg = document.getElementById('repMsg');
  const tags = Array.from(document.querySelectorAll('#repSymptoms input:checked')).map(el => el.value);
  try {{
    const r = await fetch('/api/reports/manual', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        model_slug: document.getElementById('repModel').value,
        provider_surface: document.getElementById('repSurface').value,
        symptom_tags: tags,
        severity: parseInt(document.getElementById('repSeverity').value, 10),
        summary: document.getElementById('repSummary').value
      }})
    }});
    const data = await r.json();
    msg.className = r.ok ? 'msg-ok' : 'msg-err';
    msg.textContent = r.ok ? 'Thank you! Anonymous report saved (no IP/PII stored).' : (data.detail || 'Error submitting report');
  }} catch (e) {{
    msg.className = 'msg-err'; msg.textContent = 'Submit failed: ' + e.message;
  }}
}}
async function submitTrace() {{
  const msg = document.getElementById('traceMsg');
  const raw = document.getElementById('traceInput').value;
  try {{
    const r = await fetch('/api/reports/trace', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{raw_payload: raw, source_format: 'auto'}})
    }});
    const data = await r.json();
    msg.className = r.ok ? 'msg-ok' : 'msg-err';
    msg.textContent = r.ok
      ? (data.stored ? 'Sanitized telemetry uploaded! All private content stripped.' : 'Duplicate trace ignored (already recorded).')
      : (data.detail || 'Error sanitizing trace');
  }} catch (e) {{
    msg.className = 'msg-err'; msg.textContent = 'Upload failed: ' + e.message;
  }}
}}
loadAndRender();
</script>
</body>
</html>"""


def render_markdown_report(store: Store, *, max_daily_usd: float = 0.25) -> str:
    analysis = build_full_analysis(store)
    spend = store.get_daily_spend_usd()
    lines = [
        f"# nerf-track Status Report — {analysis['verdict_label']}",
        "",
        f"- **Generated (UTC):** {analysis['generated_at_utc']}",
        f"- **Overall Status:** `{analysis['overall_status']}`",
        f"- **Summary:** {analysis['plain_reason']}",
        f"- **Attribution:** `{analysis['attribution']['regime']}` — {analysis['attribution']['explanation']}",
        f"- **Daily API Spend:** `${spend:.4f} / ${max_daily_usd:.2f}`",
        "",
        "| Model | Interface | Status | Accuracy | 95% CI | Thinking % | Observed Backend | Probes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in analysis["reports"]:
        lo, hi = r["wilson_95"]
        ts = f"{r['median_thinking_share']*100:.0f}%" if r["median_thinking_share"] is not None else "—"
        obs = ", ".join(r["observed_models"]) or "—"
        lines.append(
            f"| `{r['requested_model']}` | `{r['provider']}` | `{r['status']}` | "
            f"{r['pass_rate']*100:.0f}% | {lo*100:.0f}–{hi*100:.0f}% | {ts} | `{obs}` | {r['n_probes']} |"
        )
    return "\n".join(lines) + "\n"


def write_reports(store: Store, out_dir: Path | str = "reports", *, max_daily_usd: float = 0.25) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "dashboard.html"
    md_path = out / "latest.md"
    html_path.write_text(render_dashboard_html(store, max_daily_usd=max_daily_usd, live_mode=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(store, max_daily_usd=max_daily_usd), encoding="utf-8")
    return html_path, md_path
