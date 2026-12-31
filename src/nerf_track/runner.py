"""Multi-provider probe runner with daily spend cap, analysis builder, and remote sync."""

from __future__ import annotations

import json
import subprocess
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from nerf_track.providers.base import ProviderAdapter
from nerf_track.stats.drift import analyze_provider_series, diagnose_divergence
from nerf_track.storage import Store
from nerf_track.suite.graders import grade_response
from nerf_track.suite.registry import compute_panel_sha256, get_tasks


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.stdout.strip() if res.returncode == 0 else None
    except Exception:
        return None


def build_full_analysis(store: Store) -> dict[str, Any]:
    probes = store.list_probes()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in probes:
        grouped[(p["provider"], p["requested_model"])].append(p)

    reports = [analyze_provider_series(grouped[k]) for k in sorted(grouped.keys())]
    attribution = diagnose_divergence(reports)

    statuses = {r["status"] for r in reports}
    if "ALERT_NERF_SUSPECTED" in statuses:
        overall = "ALERT_NERF_SUSPECTED"
        verdict = "Possible Nerf Detected"
        plain_reason = next(r["plain_summary"] for r in reports if r["status"] == "ALERT_NERF_SUSPECTED")
    elif "WATCH" in statuses:
        overall = "WATCH"
        verdict = "Keep an Eye On It"
        plain_reason = next(r["plain_summary"] for r in reports if r["status"] == "WATCH")
    elif "NOMINAL" in statuses:
        overall = "NOMINAL"
        verdict = "Looks Steady"
        plain_reason = "All tracked models are passing steadily with no silent backend swaps or thinking-effort drops."
    else:
        overall = "INSUFFICIENT_DATA"
        verdict = "Building Baseline"
        total_n = len(probes)
        plain_reason = (
            f"Collected {total_n} probe(s) so far. Need 3+ days of checks to call trends — "
            "backend swaps and >100k thinking cliffs still fire immediately."
        )

    return {
        "generated_at_utc": _now_utc_iso(),
        "overall_status": overall,
        "verdict_label": verdict,
        "plain_reason": plain_reason,
        "attribution": attribution,
        "reports": reports,
        "total_probes": len(probes),
        "models": sorted({p["requested_model"] for p in probes}),
        "providers": sorted({p["provider"] for p in probes}),
    }


def _send_webhook(webhook_url: str, analysis: dict[str, Any]) -> None:
    if not webhook_url:
        return
    if analysis["overall_status"] not in {"WATCH", "ALERT_NERF_SUSPECTED"}:
        return
    try:
        httpx.post(
            webhook_url,
            json={
                "source": "nerf-track",
                "status": analysis["overall_status"],
                "verdict": analysis["verdict_label"],
                "reason": analysis["plain_reason"],
                "attribution": analysis["attribution"]["regime"],
            },
            timeout=10.0,
        )
    except Exception:
        pass


def run_probe_batch(
    *,
    store: Store,
    adapters: list[ProviderAdapter],
    targets: list[tuple[str, str, str | None]],
    profile: str = "solo_lean",
    suites: list[str] | None = None,
    trials: int = 1,
    skip_long_context: bool = False,
    max_daily_usd: float = 0.25,
    today_utc: str | None = None,
    webhook_url: str | None = None,
    dry_run: bool = False,
    notes: str | None = None,
) -> dict[str, Any]:
    tasks = get_tasks(profile, suites=suites, skip_long_context=skip_long_context)
    panel_hash = compute_panel_sha256(tasks)
    if dry_run:
        return {
            "dry_run": True,
            "profile": profile,
            "panel_sha256": panel_hash,
            "tasks": [t.task_id for t in tasks],
            "targets": targets,
            "trials": trials,
            "spend_cap_reached": False,
            "completed_probes": 0,
        }

    adapter_map = {a.name: a for a in adapters}
    day = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    current_spend = store.get_daily_spend_usd(day)
    paid_providers = {"openrouter", "gemini_api"}
    run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    started = _now_utc_iso()

    agy_adapter = adapter_map.get("agy")
    agy_ver = agy_adapter.get_cli_version() if (agy_adapter and hasattr(agy_adapter, "get_cli_version")) else None

    store.record_run(
        run_id=run_id,
        started_at_utc=started,
        profile=profile,
        panel_sha256=panel_hash,
        git_commit=_git_commit(),
        agy_cli_version=agy_ver,
        notes=notes,
        config={"targets": targets, "trials": trials, "suites": suites, "max_daily_usd": max_daily_usd},
    )

    completed = 0
    spend_cap_reached = False
    for provider_name, model_id, effort in targets:
        adapter = adapter_map.get(provider_name)
        if adapter is None:
            continue
        for task in tasks:
            for trial_idx in range(trials):
                if provider_name in paid_providers and max_daily_usd > 0 and current_spend >= max_daily_usd:
                    spend_cap_reached = True
                    continue
                resp = adapter.run_task(task, model=model_id, effort=effort)
                grade = grade_response(
                    task,
                    text=resp.text,
                    finish_reason=resp.finish_reason,
                    block_reason=resp.block_reason,
                    refusal_flag=resp.refusal_flag,
                    tool_calls=resp.tool_calls,
                )
                details = dict(grade.details)
                if resp.raw_metadata.get("reasoning_truncated"):
                    details["reasoning_truncated"] = True
                if resp.raw_metadata.get("upstream_id"):
                    details["upstream_id"] = resp.raw_metadata["upstream_id"]
                if resp.raw_metadata.get("stdin_transport") is not None:
                    details["stdin_transport"] = resp.raw_metadata["stdin_transport"]

                ts_now = f"{day}T{datetime.now(timezone.utc).strftime('%H:%M:%S')}Z"
                cost = float(resp.cost_usd or 0.0)
                store.record_probe(
                    {
                        "run_id": run_id,
                        "timestamp_utc": ts_now,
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
                        "trial_index": trial_idx,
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
                        "cost_usd": cost,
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
                current_spend += cost
                completed += 1

    store.finish_run(run_id)
    store.refresh_daily_summary_csv()
    analysis = build_full_analysis(store)
    if webhook_url:
        _send_webhook(webhook_url, analysis)
    return {
        "run_id": run_id,
        "profile": profile,
        "panel_sha256": panel_hash,
        "completed_probes": completed,
        "spend_cap_reached": spend_cap_reached,
        "daily_spend_usd": round(current_spend, 6),
        "analysis": analysis,
    }


def sync_to_remote(
    *,
    store: Store,
    remote_url: str,
    token: str,
    limit: int = 500,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Push local runs & probe results to a deployed nerf-track server via POST /api/ingest."""
    url = remote_url.rstrip("/") + "/api/ingest"
    probes = store.list_probes(limit=limit)
    if run_id:
        probes = [p for p in probes if p["run_id"] == run_id]
    if not probes:
        return {"synced_probes": 0, "status": "no_probes"}
    run_ids = {p["run_id"] for p in probes}
    runs_by_id = {r["run_id"]: r for r in store.list_runs(limit=100)}
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    synced = 0
    for rid in sorted(run_ids):
        run_meta = runs_by_id.get(rid) or {
            "run_id": rid,
            "started_at_utc": probes[0]["timestamp_utc"],
            "profile": "unknown",
            "panel_sha256": "unknown",
        }
        batch = [p for p in probes if p["run_id"] == rid]
        r = httpx.post(url, headers=headers, json={"run": run_meta, "probes": batch}, timeout=30.0)
        r.raise_for_status()
        synced += int(r.json().get("ingested_probes", len(batch)))
    return {"synced_probes": synced, "runs_synced": len(run_ids), "remote": url}
