"""Command-line interface for nerf-track."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv

from nerf_track.community.sanitizer import sanitize_trace_payload
from nerf_track.providers.agy import AgyProvider
from nerf_track.providers.catalog import DEFAULT_AGY_GEMINI_MODELS, DEFAULT_OPENROUTER_GEMINI_MODELS
from nerf_track.providers.gemini_api import GeminiApiProvider
from nerf_track.providers.openrouter import OpenRouterProvider
from nerf_track.report.dashboard import write_reports
from nerf_track.runner import build_full_analysis, run_probe_batch, sync_to_remote
from nerf_track.storage import Store
from nerf_track.suite.graders import grade_response
from nerf_track.suite.registry import VALID_PROFILES, compute_panel_sha256, get_tasks


def _get_store(data_dir: str | None = None) -> Store:
    root = Path(data_dir or os.environ.get("NERF_TRACK_DATA_DIR", "./data"))
    return Store(db_path=root / "nerf_track.db")


def _cmd_verify_suite(_args: argparse.Namespace) -> int:
    for prof in ("solo_lean", "quick", "daily", "cliff", "medical_lean", "medical"):
        tasks = get_tasks(prof)
        print(f"{prof:13s} tasks={len(tasks):2d} panel_sha256={compute_panel_sha256(tasks)}")
    failures = 0
    for task in get_tasks("daily"):
        if task.reference_solution:
            res = grade_response(task, text=f"```python\n{task.reference_solution}\n```")
            if not res.passed:
                print(f"FAIL {task.task_id}: {res.details}", file=sys.stderr)
                failures += 1
    if failures:
        return 1
    print("verify-suite: ALL reference solutions passed.")
    return 0


def _cmd_medical_inspect(args: argparse.Namespace) -> int:
    from nerf_track.suite.medical_import import load_healthbench_jsonl, load_noharm_json

    out: dict[str, object] = {}
    if args.healthbench:
        tasks = load_healthbench_jsonl(args.healthbench, limit=args.limit)
        out["healthbench"] = {"loaded": len(tasks), "panel_sha256": compute_panel_sha256(tasks)}
    if args.noharm:
        tasks = load_noharm_json(args.noharm, limit=args.limit)
        out["noharm"] = {"loaded": len(tasks), "panel_sha256": compute_panel_sha256(tasks)}
    if not out:
        out["built_in_medical_lean"] = len(get_tasks("medical_lean"))
        out["built_in_medical"] = len(get_tasks("medical"))
    print(json.dumps(out, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    load_dotenv()
    store = _get_store(args.data_dir)
    selected = {p.strip().lower() for p in args.providers.split(",") if p.strip()}
    if "all" in selected:
        selected = {"openrouter", "agy", "gemini_api"}

    adapters = []
    targets: list[tuple[str, str, str | None]] = []

    if "agy" in selected:
        adapters.append(AgyProvider(strict_cli_version=args.strict_cli_version))
        agy_models = (
            [m.strip() for m in args.agy_models.split(",") if m.strip()]
            if args.agy_models
            else list(DEFAULT_AGY_GEMINI_MODELS[:1])
        )
        for m in agy_models:
            targets.append(("agy", m, None))

    if "openrouter" in selected:
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if or_key:
            adapters.append(OpenRouterProvider(api_key=or_key))
            models = (
                [m.strip() for m in args.models.split(",") if m.strip()]
                if args.models
                else list(DEFAULT_OPENROUTER_GEMINI_MODELS)
            )
            for m in models:
                targets.append(("openrouter", m, args.effort))
        else:
            print("Skipping openrouter: OPENROUTER_API_KEY is not set.")

    if "gemini_api" in selected:
        g_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if g_key:
            adapters.append(GeminiApiProvider(api_key=g_key))
            targets.append(("gemini_api", "gemini-4-neon", args.effort))
        else:
            print("Skipping gemini_api: GEMINI_API_KEY is not set.")

    if not targets:
        print("No runnable targets available.", file=sys.stderr)
        return 1

    suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else None
    result = run_probe_batch(
        store=store,
        adapters=adapters,
        targets=targets,
        profile=args.profile,
        suites=suites,
        trials=args.trials,
        skip_long_context=args.skip_long_context,
        max_daily_usd=args.max_daily_usd,
        webhook_url=os.environ.get("NERF_TRACK_WEBHOOK_URL") or None,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(result, indent=2))
        return 0
    html_p, md_p = write_reports(store, max_daily_usd=args.max_daily_usd)
    print(f"Run {result['run_id']}: completed={result['completed_probes']} spend=${result['daily_spend_usd']:.4f} cap_reached={result['spend_cap_reached']}")
    print(f"Status: {result['analysis']['overall_status']} — {result['analysis']['plain_reason']}")
    print(f"Reports: {html_p}, {md_p}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    store = _get_store(args.data_dir)
    analysis = build_full_analysis(store)
    if args.json:
        print(json.dumps(analysis, indent=2))
    else:
        print(f"Verdict: {analysis['verdict_label']} ({analysis['overall_status']})")
        print(f"Reason:  {analysis['plain_reason']}")
        print(f"Attrib:  {analysis['attribution']['regime']} — {analysis['attribution']['explanation']}")
        for r in analysis["reports"]:
            ts = f"{r['median_thinking_share']*100:.0f}%" if r["median_thinking_share"] is not None else "n/a"
            print(f"  - [{r['provider']}] {r['requested_model']}: {r['status']} | acc={r['pass_rate']*100:.0f}% (n={r['n_probes']}) | think={ts} | observed={r['observed_models']}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    store = _get_store(args.data_dir)
    html_p, md_p = write_reports(store, out_dir=Path(args.out).parent)
    print(f"Wrote {html_p} and {md_p}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("nerf_track.web.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    load_dotenv()
    token = args.token or os.environ.get("NERF_TRACK_INGEST_TOKEN", "").strip()
    if not token:
        print("Error: --token or NERF_TRACK_INGEST_TOKEN is required.", file=sys.stderr)
        return 1
    store = _get_store(args.data_dir)
    res = sync_to_remote(store=store, remote_url=args.to, token=token, limit=args.limit, run_id=args.run_id)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_contribute(args: argparse.Namespace) -> int:
    url = args.to.rstrip("/") + "/api/reports/trace"
    files: list[Path] = []
    if args.trace:
        files.append(Path(args.trace))
    if args.scan_agy_dir:
        app_dir = Path(os.environ.get("AGY_APP_DATA_DIR") or (Path.home() / ".gemini" / "antigravity-cli"))
        brain = app_dir / "brain"
        if brain.exists():
            files.extend(sorted(brain.glob("*/.system_generated/logs/transcript_full.jsonl"))[-args.max_files:])
    if not files:
        print("No trace files found to sanitize & upload.", file=sys.stderr)
        return 1

    submitted = 0
    duplicates = 0
    for f in files:
        try:
            raw = f.read_text(encoding="utf-8")
            sanitized = sanitize_trace_payload(raw, source_format="auto")
            if args.dry_run:
                print(json.dumps(sanitized))
                submitted += 1
                continue
            r = httpx.post(url, json={"raw_payload": sanitized, "source_format": sanitized["source_format"]}, timeout=15.0)
            if r.status_code == 200:
                if r.json().get("stored"):
                    submitted += 1
                else:
                    duplicates += 1
        except Exception as exc:
            print(f"Skipped {f.name}: {exc}", file=sys.stderr)
    print(f"Contribute complete: submitted={submitted} duplicates={duplicates} scanned={len(files)}")
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    repo = Path.cwd()
    cron_line = (
        f"15 5 * * * cd {repo} && ./scripts/run_local_agy_sync.sh >> data/scheduler.log 2>&1"
    )
    systemd_svc = f"""[Unit]
Description=nerf-track daily local agy harness probe & Railway sync

[Service]
Type=oneshot
WorkingDirectory={repo}
ExecStart={repo}/scripts/run_local_agy_sync.sh
"""
    systemd_timer = """[Unit]
Description=Run nerf-track daily at 05:15 UTC

[Timer]
OnCalendar=*-*-* 05:15:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
"""
    if args.print_templates:
        print("# Cron entry (crontab -e):")
        print(cron_line)
        print("\n# ~/.config/systemd/user/nerf-track.service")
        print(systemd_svc)
        print("# ~/.config/systemd/user/nerf-track.timer")
        print(systemd_timer)
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    from nerf_track.watch import BackoffPolicy, run_watch_loop

    load_dotenv()
    store = _get_store(args.data_dir)
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(DEFAULT_AGY_GEMINI_MODELS)
    )
    profiles = tuple(p.strip() for p in args.profiles.split(",") if p.strip())
    sync_url = (args.sync_to or os.environ.get("NERF_TRACK_REMOTE_URL", "")).strip()
    ingest_token = os.environ.get("NERF_TRACK_INGEST_TOKEN", "").strip()

    sync_fn = None
    if sync_url and ingest_token:
        def _sync_one(rid: str) -> None:
            sync_to_remote(store=store, remote_url=sync_url, token=ingest_token, run_id=rid, limit=50)
        sync_fn = _sync_one

    policy = BackoffPolicy(
        base_interval_seconds=max(30.0, float(args.base_interval)),
        max_backoff_seconds=max(60.0, float(args.max_backoff)),
        red_threshold=max(0.05, min(0.8, float(args.min_quota))),
    )
    res = run_watch_loop(
        store=store,
        adapter=AgyProvider(),
        models=models,
        profiles=profiles,
        policy=policy,
        sync_fn=sync_fn,
        max_ticks=args.max_ticks,
        log_fn=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nerf-track", description="Longitudinal LLM drift & nerfing monitor")
    parser.add_argument("--data-dir", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-suite", help="Verify reference solutions and print canonical panel_sha256")
    p_ver.set_defaults(func=_cmd_verify_suite)

    p_run = sub.add_parser("run", help="Run probes against agy, OpenRouter, or Direct Gemini API")
    p_run.add_argument("--profile", default="solo_lean", choices=VALID_PROFILES)
    p_run.add_argument("--providers", default="agy", help="Comma-separated: agy,openrouter,gemini_api,all")
    p_run.add_argument("--models", default="", help="OpenRouter model slugs (comma-separated)")
    p_run.add_argument("--agy-models", default="", help="Antigravity CLI model IDs (comma-separated)")
    p_run.add_argument("--effort", default="low")
    p_run.add_argument("--suites", default="")
    p_run.add_argument("--trials", type=int, default=1)
    p_run.add_argument("--skip-long-context", action="store_true")
    p_run.add_argument("--strict-cli-version", default=None)
    p_run.add_argument("--max-daily-usd", type=float, default=0.25)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_an = sub.add_parser("analyze", help="Run statistical drift analysis")
    p_an.add_argument("--json", action="store_true")
    p_an.set_defaults(func=_cmd_analyze)

    p_rep = sub.add_parser("report", help="Generate static HTML and Markdown reports")
    p_rep.add_argument("--out", default="reports/dashboard.html")
    p_rep.set_defaults(func=_cmd_report)

    p_srv = sub.add_parser("serve", help="Start FastAPI dashboard & API server")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    p_syn = sub.add_parser("sync", help="Push local probe runs to deployed Railway server")
    p_syn.add_argument("--to", required=True)
    p_syn.add_argument("--token", default="")
    p_syn.add_argument("--limit", type=int, default=500)
    p_syn.add_argument("--run-id", default=None)
    p_syn.set_defaults(func=_cmd_sync)

    p_con = sub.add_parser("contribute", help="Client-side sanitize and anonymously upload traces")
    p_con.add_argument("--to", required=True)
    p_con.add_argument("--trace", default=None)
    p_con.add_argument("--scan-agy-dir", action="store_true", help="Scan local agy transcript_full.jsonl history passively")
    p_con.add_argument("--max-files", type=int, default=50)
    p_con.add_argument("--dry-run", action="store_true")
    p_con.set_defaults(func=_cmd_contribute)

    p_sch = sub.add_parser("schedule", help="Print cron & systemd --user templates")
    p_sch.add_argument("--print", dest="print_templates", action="store_true", default=True)
    p_sch.set_defaults(func=_cmd_schedule)

    p_med = sub.add_parser("medical", help="Inspect external HealthBench/NOHARM files")
    p_med.add_argument("action", choices=["inspect"])
    p_med.add_argument("--healthbench", default=None)
    p_med.add_argument("--noharm", default=None)
    p_med.add_argument("--limit", type=int, default=50)
    p_med.set_defaults(func=_cmd_medical_inspect)

    p_wat = sub.add_parser("watch", help="Run adaptive Poisson-jittered local agy watcher with backoff & quota governor")
    p_wat.add_argument("--base-interval", type=float, default=90.0, help="Mean seconds between probes (min 30s, Poisson jitter 0.5x-2.0x)")
    p_wat.add_argument("--max-backoff", type=float, default=1800.0, help="Maximum exponential backoff seconds")
    p_wat.add_argument("--min-quota", type=float, default=0.20, help="Pause when Gemini quota falls below this fraction")
    p_wat.add_argument("--models", default="", help="Comma-separated agy model IDs")
    p_wat.add_argument("--profiles", default="solo_lean,medical_lean", help="Comma-separated profiles to rotate")
    p_wat.add_argument("--sync-to", default="", help="Remote Railway URL for live per-tick sync")
    p_wat.add_argument("--max-ticks", type=int, default=0, help="Stop after N ticks (0 = run continuously)")
    p_wat.set_defaults(func=_cmd_watch)

    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
