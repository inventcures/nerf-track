"""Tests at the Web API & Dashboard Seam (nerf_track.web.app via FastAPI TestClient)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from nerf_track.runner import run_probe_batch
from nerf_track.providers.base import ProviderResponse
from nerf_track.storage import Store
from nerf_track.web.app import AppSettings, create_app


def _make_client(tmp_path: Path) -> tuple[TestClient, Store]:
    store = Store(db_path=tmp_path / "nerf_track.db")
    settings = AppSettings(
        data_dir=tmp_path,
        ingest_token="ingest-secret-123",
        admin_token="admin-secret-456",
        max_daily_usd=0.25,
        scheduler_enabled=False,
        profile="solo_lean",
        targets=("google/gemini-4-neon", "google/gemini-4-hydrogen", "google/gemini-helium"),
    )
    app = create_app(store=store, settings=settings)
    return TestClient(app), store


def test_health_status_catalog_and_dashboard_html(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    assert client.get("/health").status_code == 200
    status = client.get("/api/status")
    assert status.status_code == 200
    s_json = status.json()
    assert s_json["max_daily_usd"] == 0.25
    assert "panel_sha256" in s_json

    cat = client.get("/api/catalog").json()
    assert {"gemini", "qwen", "kimi", "claude", "chatgpt"} <= set(cat["families"].keys())

    html = client.get("/")
    assert html.status_code == 200
    assert "Is it nerfed right now?" in html.text
    assert "Days" in html.text and "Weeks" in html.text and "Months" in html.text and "Years" in html.text
    assert "Privacy Preview" in html.text


def test_ingest_auth_and_multi_scale_timeseries(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    # Unauthorized without Bearer token
    r_bad = client.post("/api/ingest", json={"run": {}, "probes": []})
    assert r_bad.status_code == 401

    payload = {
        "run": {
            "run_id": "agy-run-1",
            "started_at_utc": "2026-12-30T06:00:00Z",
            "profile": "quick",
            "panel_sha256": "abc123",
            "agy_cli_version": "1.6.7",
        },
        "probes": [
            {
                "run_id": "agy-run-1",
                "timestamp_utc": "2026-12-01T06:00:00Z",
                "provider": "agy",
                "requested_model": "gemini-4-neon-high",
                "observed_model": "gemini-4-neon-high",
                "task_id": "code_lru_ttl",
                "suite": "coding",
                "passed": True,
                "score": 1.0,
                "thinking_share": 0.44,
                "duration_seconds": 3.1,
                "cost_usd": 0.0,
                "status": "SUCCESS",
            },
            {
                "run_id": "agy-run-1",
                "timestamp_utc": "2026-12-31T06:00:00Z",
                "provider": "agy",
                "requested_model": "gemini-4-neon-high",
                "observed_model": "gemini-4-neon-s",
                "model_mismatch": True,
                "task_id": "code_lru_ttl",
                "suite": "coding",
                "passed": False,
                "score": 0.0,
                "thinking_share": 0.25,
                "duration_seconds": 2.1,
                "cost_usd": 0.0,
                "status": "SUCCESS",
            },
        ],
    }
    r_ok = client.post(
        "/api/ingest",
        headers={"Authorization": "Bearer ingest-secret-123"},
        json=payload,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["ingested_probes"] == 2

    for scale in ("day", "week", "month", "year"):
        ts = client.get(f"/api/timeseries?scale={scale}&model=gemini-4-neon-high")
        assert ts.status_code == 200
        body = ts.json()
        assert body["scale"] == scale
        assert len(body["points"]) >= 1

    analysis = client.get("/api/analysis").json()
    assert analysis["overall_status"] == "ALERT_NERF_SUSPECTED"


def test_anonymous_manual_report_and_sanitized_trace_submission(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    rep = client.post(
        "/api/reports/manual",
        json={
            "model_slug": "google/gemini-4-neon",
            "provider_surface": "agy",
            "symptom_tags": ["thinking_drop"],
            "severity": 4,
            "summary": "email bob@example.com key=sk-or-v1-secretkey9999999999",
        },
    )
    assert rep.status_code == 200
    trace_payload = json.dumps(
        {
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-31T08:00:00Z",
            "model": "gemini-4-neon-s",
            "input_tokens": 120000,
            "output_tokens": 400,
            "thinking": "PRIVATE_THOUGHT_DO_NOT_STORE",
            "content": "PRIVATE_ANSWER_DO_NOT_STORE",
        }
    )
    t1 = client.post("/api/reports/trace", json={"raw_payload": trace_payload, "source_format": "auto"})
    assert t1.status_code == 200
    assert t1.json()["stored"] is True
    assert "PRIVATE_THOUGHT_DO_NOT_STORE" not in t1.text

    # Duplicate trace rejected cleanly
    t2 = client.post("/api/reports/trace", json={"raw_payload": trace_payload, "source_format": "auto"})
    assert t2.status_code == 200
    assert t2.json()["stored"] is False

    comm = client.get("/api/community/summary").json()
    assert comm["manual_reports_count"] == 1
    assert comm["traces_count"] == 1
    assert "bob@example.com" not in json.dumps(comm)
    assert "PRIVATE_THOUGHT_DO_NOT_STORE" not in json.dumps(comm)


def test_trigger_run_requires_admin_auth(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    assert client.post("/api/trigger-run").status_code == 401


def test_runner_enforces_daily_spend_cap(tmp_path: Path) -> None:
    store = Store(db_path=tmp_path / "cap.db")
    store.record_run(run_id="prev", started_at_utc="2026-12-31T01:00:00Z", profile="solo_lean", panel_sha256="h")
    store.record_probe(
        {
            "run_id": "prev",
            "timestamp_utc": "2026-12-31T01:00:05Z",
            "provider": "openrouter",
            "requested_model": "google/gemini-4-neon",
            "task_id": "code_lru_ttl",
            "suite": "coding",
            "passed": True,
            "score": 1.0,
            "status": "SUCCESS",
            "cost_usd": 0.30,
        }
    )

    called = {"n": 0}

    class FakeAdapter:
        name = "openrouter"

        def run_task(self, task, *, model, effort=None):
            called["n"] += 1
            return ProviderResponse(provider="openrouter", requested_model=model, text="FINAL_ANSWER: 213", cost_usd=0.05)

    res = run_probe_batch(
        store=store,
        adapters=[FakeAdapter()],
        targets=[("openrouter", "google/gemini-4-neon", "low")],
        profile="solo_lean",
        max_daily_usd=0.25,
        today_utc="2026-12-31",
    )
    assert res["spend_cap_reached"] is True
    assert called["n"] == 0
