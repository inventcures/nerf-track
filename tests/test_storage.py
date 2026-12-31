"""Tests at the Persistence Seam (nerf_track.storage.Store) using real SQLite WAL."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

from nerf_track.storage import Store


def _make_store(tmp_path: Path) -> Store:
    return Store(
        db_path=tmp_path / "nerf_track.db",
        jsonl_path=tmp_path / "runs.jsonl",
        csv_path=tmp_path / "daily_summary.csv",
    )


def _sample_probe(
    *,
    run_id: str = "run-1",
    timestamp_utc: str = "2026-12-31T06:00:00Z",
    provider: str = "openrouter",
    requested_model: str = "google/gemini-4-neon",
    observed_model: str = "google/gemini-4-neon",
    task_id: str = "code_lru_ttl",
    suite: str = "coding",
    passed: bool = True,
    score: float = 1.0,
    thinking_tokens: int = 120,
    total_output_tokens: int = 300,
    cost_usd: float = 0.0125,
) -> dict:
    return {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "provider": provider,
        "requested_model": requested_model,
        "requested_effort": "low",
        "observed_model": observed_model,
        "observed_provider": "google-ai-studio",
        "model_mismatch": observed_model != requested_model,
        "response_id": "resp-abc",
        "generation_id": "gen-123",
        "conversation_id": None,
        "task_id": task_id,
        "suite": suite,
        "trial_index": 0,
        "passed": passed,
        "score": score,
        "refused": False,
        "status": "SUCCESS",
        "finish_reason": "stop",
        "block_reason": None,
        "error_message": None,
        "input_tokens": 500,
        "answer_tokens": total_output_tokens - thinking_tokens,
        "thinking_tokens": thinking_tokens,
        "total_output_tokens": total_output_tokens,
        "cache_read_tokens": 0,
        "total_tokens": 500 + total_output_tokens,
        "thinking_share": thinking_tokens / total_output_tokens,
        "cost_usd": cost_usd,
        "response_chars": 420,
        "thinking_chars": 210,
        "duration_seconds": 2.4,
        "tokens_per_second": 125.0,
        "num_turns": 1,
        "tool_calls_count": 0,
        "cli_version": None,
        "sdk_version": "openrouter-http",
        "grader_details": {"tests_passed": 6, "tests_total": 6},
    }


def test_sqlite_initializes_in_wal_mode(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    conn = sqlite3.connect(store.db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert mode.lower() == "wal"


def test_record_run_and_probes_roundtrip_with_exports(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.record_run(
        run_id="run-1",
        started_at_utc="2026-12-31T06:00:00Z",
        profile="solo_lean",
        panel_sha256="deadbeef",
        git_commit="abc1234",
        agy_cli_version="1.6.7",
        genai_sdk_version="1.0.0",
        notes="smoke",
        config={"effort": "low"},
    )
    store.record_probe(_sample_probe(cost_usd=0.015, passed=True))
    store.record_probe(
        _sample_probe(
            task_id="reason_crt_schedule",
            suite="reasoning",
            cost_usd=0.010,
            passed=False,
            score=0.0,
        )
    )
    store.finish_run("run-1", "2026-12-31T06:00:15Z")
    store.refresh_daily_summary_csv()

    probes = store.list_probes(provider="openrouter", model="google/gemini-4-neon")
    assert len(probes) == 2
    assert {p["task_id"] for p in probes} == {"code_lru_ttl", "reason_crt_schedule"}
    assert probes[0]["grader_details"] == {"tests_passed": 6, "tests_total": 6}

    jsonl_lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert len(jsonl_lines) == 2
    assert json.loads(jsonl_lines[0])["generation_id"] == "gen-123"

    with (tmp_path / "daily_summary.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["date_utc"] == "2026-12-31"
    assert rows[0]["n_probes"] == "2"
    assert float(rows[0]["pass_rate"]) == 0.5


def test_daily_spend_sums_only_matching_utc_date(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.record_run(
        run_id="r-old",
        started_at_utc="2026-12-30T10:00:00Z",
        profile="solo_lean",
        panel_sha256="hash",
    )
    store.record_probe(_sample_probe(run_id="r-old", timestamp_utc="2026-12-30T10:00:05Z", cost_usd=0.10))
    store.record_run(
        run_id="r-today",
        started_at_utc="2026-12-31T05:00:00Z",
        profile="solo_lean",
        panel_sha256="hash",
    )
    store.record_probe(_sample_probe(run_id="r-today", timestamp_utc="2026-12-31T05:00:05Z", cost_usd=0.04))
    store.record_probe(
        _sample_probe(
            run_id="r-today",
            timestamp_utc="2026-12-31T05:01:00Z",
            task_id="lc_short",
            cost_usd=0.06,
        )
    )

    assert abs(store.get_daily_spend_usd("2026-12-31") - 0.10) < 1e-9
    assert abs(store.get_daily_spend_usd("2026-12-30") - 0.10) < 1e-9
    assert store.get_daily_spend_usd("2026-12-29") == 0.0


def test_manual_reports_and_deduplicated_anonymous_traces(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    report_id = store.record_manual_report(
        {
            "timestamp_utc": "2026-12-31T07:00:00Z",
            "model_slug": "google/gemini-4-neon",
            "model_family": "gemini",
            "provider_surface": "agy",
            "symptom_tags": ["thinking_drop", "long_context_cliff"],
            "severity": 4,
            "observed_model_hint": "gemini-4-neon-s",
            "prompt_size_bucket": ">100k",
            "summary": "Thinking dropped near 110k tokens.",
        }
    )
    assert report_id > 0

    trace = {
        "timestamp_utc": "2026-12-31T07:05:00Z",
        "source_format": "agy_transcript",
        "provider_surface": "agy",
        "requested_model": "gemini-4-neon-xhigh",
        "observed_model": "gemini-4-neon-s",
        "observed_provider": "google-antigravity",
        "input_tokens": 112000,
        "output_tokens": 420,
        "thinking_tokens": 20,
        "thinking_share": 20 / 420,
        "duration_seconds": 3.5,
        "finish_reason": "stop",
        "tool_calls_count": 1,
        "cli_version": "1.6.7",
        "dedup_hash": "sha256-unique-trace-1",
    }
    first = store.record_anonymous_trace(trace)
    duplicate = store.record_anonymous_trace(trace)
    assert first is True
    assert duplicate is False

    summary = store.get_community_summary()
    assert summary["manual_reports_count"] == 1
    assert summary["traces_count"] == 1
    assert summary["manual_reports"][0]["symptom_tags"] == ["thinking_drop", "long_context_cliff"]
    assert summary["traces"][0]["observed_model"] == "gemini-4-neon-s"
