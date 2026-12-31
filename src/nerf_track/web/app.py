"""FastAPI application serving the lay-user dashboard, APIs, anonymous reports, and scheduler."""

from __future__ import annotations

import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from nerf_track.community.aggregation import aggregate_community_signals
from nerf_track.community.rate_limit import SlidingWindowRateLimiter
from nerf_track.community.sanitizer import sanitize_trace_payload, validate_manual_report
from nerf_track.providers.catalog import DEFAULT_OPENROUTER_GEMINI_MODELS, list_catalog_by_family
from nerf_track.providers.gemini_api import GeminiApiProvider
from nerf_track.providers.openrouter import OpenRouterProvider
from nerf_track.report.dashboard import render_dashboard_html
from nerf_track.runner import build_full_analysis, run_probe_batch
from nerf_track.stats.drift import build_multi_scale_timeseries, summarize_medical_benchmarks
from nerf_track.storage import Store
from nerf_track.suite.registry import compute_panel_sha256, get_tasks


@dataclass
class AppSettings:
    data_dir: Path = Path("./data")
    openrouter_api_key: str = ""
    gemini_api_key: str = ""
    ingest_token: str = ""
    admin_token: str = ""
    webhook_url: str = ""
    profile: str = "solo_lean"
    effort: str = "low"
    targets: tuple[str, ...] = DEFAULT_OPENROUTER_GEMINI_MODELS
    provider_order: tuple[str, ...] = ()
    fetch_generation_details: bool = True
    schedule_hours: float = 24.0
    scheduler_enabled: bool = False
    max_daily_usd: float = 0.25
    rate_limit_per_hour: int = 30
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> AppSettings:
        load_dotenv()
        targets_raw = os.environ.get("NERF_TRACK_TARGETS", "")
        targets = tuple(t.strip() for t in targets_raw.split(",") if t.strip()) or DEFAULT_OPENROUTER_GEMINI_MODELS
        order_raw = os.environ.get("NERF_TRACK_OPENROUTER_PROVIDER_ORDER", "")
        order = tuple(p.strip() for p in order_raw.split(",") if p.strip())
        return cls(
            data_dir=Path(os.environ.get("NERF_TRACK_DATA_DIR", "./data")),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
            gemini_api_key=(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip(),
            ingest_token=os.environ.get("NERF_TRACK_INGEST_TOKEN", "").strip(),
            admin_token=os.environ.get("NERF_TRACK_ADMIN_TOKEN", "").strip(),
            webhook_url=os.environ.get("NERF_TRACK_WEBHOOK_URL", "").strip(),
            profile=os.environ.get("NERF_TRACK_PROFILE", "solo_lean").strip() or "solo_lean",
            effort=os.environ.get("NERF_TRACK_EFFORT", "low").strip() or "low",
            targets=targets,
            provider_order=order,
            fetch_generation_details=os.environ.get("NERF_TRACK_FETCH_GENERATION_DETAILS", "true").lower() == "true",
            schedule_hours=float(os.environ.get("NERF_TRACK_SCHEDULE_HOURS", "24")),
            scheduler_enabled=os.environ.get("NERF_TRACK_SCHEDULER_ENABLED", "false").lower() == "true",
            max_daily_usd=float(os.environ.get("NERF_TRACK_MAX_DAILY_USD", "0.25")),
        )


class TraceSubmission(BaseModel):
    raw_payload: str | dict[str, Any]
    source_format: str = "auto"
    requested_model: str | None = None
    cli_version: str | None = None


class IngestPayload(BaseModel):
    run: dict[str, Any]
    probes: list[dict[str, Any]]


def _check_bearer(authorization: str | None, expected: str) -> None:
    if not expected:
        raise HTTPException(status_code=503, detail="Endpoint token is not configured on server.")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    provided = authorization.split(" ", 1)[1].strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid Bearer token.")


def _execute_configured_run(store: Store, settings: AppSettings) -> dict[str, Any]:
    adapters = []
    targets: list[tuple[str, str, str | None]] = []
    if settings.openrouter_api_key:
        adapters.append(
            OpenRouterProvider(
                api_key=settings.openrouter_api_key,
                provider_order=list(settings.provider_order) or None,
                fetch_generation_details=settings.fetch_generation_details,
            )
        )
        for slug in settings.targets:
            targets.append(("openrouter", slug, settings.effort))
    if settings.gemini_api_key:
        adapters.append(GeminiApiProvider(api_key=settings.gemini_api_key))
        targets.append(("gemini_api", "gemini-4-neon", settings.effort))
    if not adapters:
        return {"skipped": True, "reason": "No API keys configured."}
    return run_probe_batch(
        store=store,
        adapters=adapters,
        targets=targets,
        profile=settings.profile,
        max_daily_usd=settings.max_daily_usd,
        webhook_url=settings.webhook_url or None,
    )


def create_app(
    *,
    store: Store | None = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    db = store or Store(db_path=cfg.data_dir / "nerf_track.db")
    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_per_hour, window_seconds=3600)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task: asyncio.Task | None = None
        if cfg.scheduler_enabled and (cfg.openrouter_api_key or cfg.gemini_api_key):
            interval = max(300.0, cfg.schedule_hours * 3600.0)

            async def _loop() -> None:
                while True:
                    await asyncio.sleep(interval)
                    await asyncio.to_thread(_execute_configured_run, db, cfg)

            task = asyncio.create_task(_loop())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()

    app = FastAPI(title="nerf-track", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "nerf-track"}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return render_dashboard_html(db, max_daily_usd=cfg.max_daily_usd, live_mode=True)

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        analysis = build_full_analysis(db)
        return {
            "overall_status": analysis["overall_status"],
            "verdict_label": analysis["verdict_label"],
            "plain_reason": analysis["plain_reason"],
            "total_probes": analysis["total_probes"],
            "models": analysis["models"],
            "providers": analysis["providers"],
            "profile": cfg.profile,
            "panel_sha256": compute_panel_sha256(get_tasks(cfg.profile)),
            "daily_spend_usd": round(db.get_daily_spend_usd(), 6),
            "max_daily_usd": cfg.max_daily_usd,
            "scheduler_enabled": cfg.scheduler_enabled,
            "targets": list(cfg.targets),
        }

    @app.get("/api/analysis")
    def api_analysis() -> dict[str, Any]:
        return build_full_analysis(db)

    @app.get("/api/timeseries")
    def api_timeseries(
        scale: str = Query("day", pattern="^(day|week|month|year)$"),
        model: str | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        probes = db.list_probes()
        return build_multi_scale_timeseries(probes, scale=scale, model=model, provider=provider)

    @app.get("/api/runs")
    def api_runs(
        provider: str | None = None,
        model: str | None = None,
        suite: str | None = None,
        limit: int = Query(100, ge=1, le=2000),
    ) -> dict[str, Any]:
        return {
            "runs": db.list_runs(limit=50),
            "probes": db.list_probes(provider=provider, model=model, suite=suite, limit=limit),
        }

    @app.get("/api/catalog")
    def api_catalog() -> dict[str, Any]:
        return {"families": list_catalog_by_family()}

    @app.get("/api/medical/summary")
    def api_medical_summary(model: str | None = None) -> dict[str, Any]:
        probes = db.list_probes(model=model)
        return summarize_medical_benchmarks(probes)

    @app.get("/api/community/summary")
    def api_community_summary() -> dict[str, Any]:
        return aggregate_community_signals(db.get_community_summary())

    @app.post("/api/reports/manual")
    def post_manual_report(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        client_key = request.client.host if request.client else "anon"
        if not limiter.allow(f"manual:{client_key}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
        try:
            validated = validate_manual_report(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rep_id = db.record_manual_report(validated)
        return {"stored": True, "id": rep_id, "sanitized": validated}

    @app.post("/api/reports/trace")
    def post_trace(body: TraceSubmission, request: Request) -> dict[str, Any]:
        client_key = request.client.host if request.client else "anon"
        if not limiter.allow(f"trace:{client_key}"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
        try:
            sanitized = sanitize_trace_payload(
                body.raw_payload,
                source_format=body.source_format,
                requested_model_override=body.requested_model,
                cli_version=body.cli_version,
            )
        except (ValueError, Exception) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid trace payload: {exc}") from exc
        stored = db.record_anonymous_trace(sanitized)
        return {"stored": stored, "sanitized": sanitized}

    @app.post("/api/ingest")
    def post_ingest(
        body: IngestPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_bearer(authorization, cfg.ingest_token)
        r = body.run
        if not r.get("run_id"):
            raise HTTPException(status_code=400, detail="run.run_id is required.")
        db.record_run(
            run_id=str(r["run_id"]),
            started_at_utc=str(r.get("started_at_utc") or "1970-01-01T00:00:00Z"),
            profile=str(r.get("profile") or "unknown"),
            panel_sha256=str(r.get("panel_sha256") or "unknown"),
            git_commit=r.get("git_commit"),
            agy_cli_version=r.get("agy_cli_version"),
            genai_sdk_version=r.get("genai_sdk_version"),
            notes=r.get("notes"),
            config=r.get("config") or {},
        )
        count = 0
        for p in body.probes:
            rec = dict(p)
            rec["run_id"] = str(r["run_id"])
            db.record_probe(rec)
            count += 1
        db.finish_run(str(r["run_id"]))
        db.refresh_daily_summary_csv()
        return {"ingested_probes": count, "run_id": str(r["run_id"])}

    @app.post("/api/trigger-run")
    async def post_trigger_run(
        authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        _check_bearer(authorization, cfg.admin_token)
        result = await asyncio.to_thread(_execute_configured_run, db, cfg)
        return JSONResponse(result)

    return app


app = create_app()
