"""Append-only SQLite WAL persistence with JSONL and daily CSV exports."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DAILY_CSV_FIELDS = [
    "date_utc",
    "provider",
    "requested_model",
    "n_probes",
    "n_passed",
    "pass_rate",
    "wilson_low_95",
    "wilson_high_95",
    "refusal_rate",
    "median_thinking_share",
    "median_duration_seconds",
    "total_cost_usd",
    "observed_models",
    "observed_providers",
    "cli_versions",
]


def _wilson_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    """Thread-safe SQLite WAL store paired with JSONL and daily CSV exports."""

    def __init__(
        self,
        db_path: Path | str,
        jsonl_path: Path | str | None = None,
        csv_path: Path | str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path) if jsonl_path else self.db_path.parent / "runs.jsonl"
        self.csv_path = Path(csv_path) if csv_path else self.db_path.parent / "daily_summary.csv"
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT,
                    profile TEXT NOT NULL,
                    panel_sha256 TEXT NOT NULL,
                    git_commit TEXT,
                    agy_cli_version TEXT,
                    genai_sdk_version TEXT,
                    notes TEXT,
                    config_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS probe_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    requested_effort TEXT,
                    observed_model TEXT,
                    observed_provider TEXT,
                    model_mismatch INTEGER NOT NULL DEFAULT 0,
                    response_id TEXT,
                    generation_id TEXT,
                    conversation_id TEXT,
                    task_id TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    trial_index INTEGER NOT NULL DEFAULT 0,
                    passed INTEGER NOT NULL,
                    score REAL NOT NULL,
                    refused INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    finish_reason TEXT,
                    block_reason TEXT,
                    error_message TEXT,
                    input_tokens INTEGER,
                    answer_tokens INTEGER,
                    thinking_tokens INTEGER,
                    total_output_tokens INTEGER,
                    cache_read_tokens INTEGER,
                    total_tokens INTEGER,
                    thinking_share REAL,
                    cost_usd REAL,
                    response_chars INTEGER,
                    thinking_chars INTEGER,
                    duration_seconds REAL,
                    tokens_per_second REAL,
                    num_turns INTEGER,
                    tool_calls_count INTEGER,
                    cli_version TEXT,
                    sdk_version TEXT,
                    grader_details_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_probe_results_ts ON probe_results(timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_probe_results_model ON probe_results(provider, requested_model);
                CREATE INDEX IF NOT EXISTS idx_probe_results_task ON probe_results(task_id);

                CREATE TABLE IF NOT EXISTS manual_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    model_slug TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    provider_surface TEXT NOT NULL,
                    symptom_tags_json TEXT NOT NULL,
                    severity INTEGER NOT NULL,
                    observed_model_hint TEXT,
                    prompt_size_bucket TEXT,
                    summary TEXT
                );

                CREATE TABLE IF NOT EXISTS anonymous_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    source_format TEXT NOT NULL,
                    provider_surface TEXT NOT NULL,
                    requested_model TEXT,
                    observed_model TEXT,
                    observed_provider TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    thinking_tokens INTEGER,
                    thinking_share REAL,
                    duration_seconds REAL,
                    finish_reason TEXT,
                    tool_calls_count INTEGER,
                    cli_version TEXT,
                    dedup_hash TEXT NOT NULL UNIQUE
                );
                """
            )

    def record_run(
        self,
        *,
        run_id: str,
        started_at_utc: str,
        profile: str,
        panel_sha256: str,
        git_commit: str | None = None,
        agy_cli_version: str | None = None,
        genai_sdk_version: str | None = None,
        notes: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, started_at_utc, profile, panel_sha256,
                    git_commit, agy_cli_version, genai_sdk_version, notes, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    started_at_utc,
                    profile,
                    panel_sha256,
                    git_commit,
                    agy_cli_version,
                    genai_sdk_version,
                    notes,
                    json.dumps(config or {}, sort_keys=True),
                ),
            )

    def finish_run(self, run_id: str, finished_at_utc: str | None = None) -> None:
        ts = finished_at_utc or _now_utc_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE runs SET finished_at_utc = ? WHERE run_id = ?",
                (ts, run_id),
            )

    def record_probe(self, result: dict[str, Any], *, append_jsonl: bool = True) -> int:
        grader_details = result.get("grader_details") or {}
        record = {
            "run_id": result["run_id"],
            "timestamp_utc": result.get("timestamp_utc") or _now_utc_iso(),
            "provider": result["provider"],
            "requested_model": result["requested_model"],
            "requested_effort": result.get("requested_effort"),
            "observed_model": result.get("observed_model"),
            "observed_provider": result.get("observed_provider"),
            "model_mismatch": int(bool(result.get("model_mismatch", False))),
            "response_id": result.get("response_id"),
            "generation_id": result.get("generation_id"),
            "conversation_id": result.get("conversation_id"),
            "task_id": result["task_id"],
            "suite": result["suite"],
            "trial_index": int(result.get("trial_index", 0)),
            "passed": int(bool(result.get("passed", False))),
            "score": float(result.get("score", 0.0)),
            "refused": int(bool(result.get("refused", False))),
            "status": result.get("status") or "UNKNOWN",
            "finish_reason": result.get("finish_reason"),
            "block_reason": result.get("block_reason"),
            "error_message": result.get("error_message"),
            "input_tokens": result.get("input_tokens"),
            "answer_tokens": result.get("answer_tokens"),
            "thinking_tokens": result.get("thinking_tokens"),
            "total_output_tokens": result.get("total_output_tokens"),
            "cache_read_tokens": result.get("cache_read_tokens"),
            "total_tokens": result.get("total_tokens"),
            "thinking_share": result.get("thinking_share"),
            "cost_usd": result.get("cost_usd"),
            "response_chars": result.get("response_chars"),
            "thinking_chars": result.get("thinking_chars"),
            "duration_seconds": result.get("duration_seconds"),
            "tokens_per_second": result.get("tokens_per_second"),
            "num_turns": result.get("num_turns"),
            "tool_calls_count": result.get("tool_calls_count"),
            "cli_version": result.get("cli_version"),
            "sdk_version": result.get("sdk_version"),
            "grader_details_json": json.dumps(grader_details, sort_keys=True),
        }
        cols = list(record.keys())
        placeholders = ", ".join("?" for _ in cols)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                f"INSERT INTO probe_results ({', '.join(cols)}) VALUES ({placeholders})",
                [record[c] for c in cols],
            )
            row_id = int(cur.lastrowid)
        if append_jsonl:
            export = dict(record)
            export["id"] = row_id
            export["passed"] = bool(export["passed"])
            export["refused"] = bool(export["refused"])
            export["model_mismatch"] = bool(export["model_mismatch"])
            export["grader_details"] = grader_details
            export.pop("grader_details_json", None)
            with self._lock, self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(export, sort_keys=True) + "\n")
        return row_id

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            out.append(d)
        return out

    def list_probes(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        suite: str | None = None,
        since_utc: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if provider:
            clauses.append("provider = ?")
            params.append(provider)
        if model:
            clauses.append("requested_model = ?")
            params.append(model)
        if suite:
            clauses.append("suite = ?")
            params.append(suite)
        if since_utc:
            clauses.append("timestamp_utc >= ?")
            params.append(since_utc)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM probe_results {where} ORDER BY timestamp_utc ASC, id ASC"
        if limit is not None:
            sql = f"SELECT * FROM (SELECT * FROM probe_results {where} ORDER BY timestamp_utc DESC, id DESC LIMIT ?) ORDER BY timestamp_utc ASC, id ASC"
            params.append(int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["passed"] = bool(d["passed"])
            d["refused"] = bool(d["refused"])
            d["model_mismatch"] = bool(d["model_mismatch"])
            d["grader_details"] = json.loads(d.pop("grader_details_json") or "{}")
            out.append(d)
        return out

    def get_daily_spend_usd(self, date_utc: str | None = None) -> float:
        day = date_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(COALESCE(cost_usd, 0.0)), 0.0)
                FROM probe_results
                WHERE substr(timestamp_utc, 1, 10) = ?
                """,
                (day,),
            ).fetchone()
        return float(row[0] or 0.0)

    def refresh_daily_summary_csv(self) -> list[dict[str, Any]]:
        probes = self.list_probes()
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for p in probes:
            key = (p["timestamp_utc"][:10], p["provider"], p["requested_model"])
            grouped[key].append(p)
        rows: list[dict[str, Any]] = []
        for (day, provider, req_model) in sorted(grouped.keys()):
            items = grouped[(day, provider, req_model)]
            n = len(items)
            k = sum(1 for x in items if x["passed"])
            ref = sum(1 for x in items if x["refused"])
            lo, hi = _wilson_95(k, n)
            ts_vals = [float(x["thinking_share"]) for x in items if x["thinking_share"] is not None]
            dur_vals = [float(x["duration_seconds"]) for x in items if x["duration_seconds"] is not None]
            cost = sum(float(x["cost_usd"] or 0.0) for x in items)
            obs_models = sorted({x["observed_model"] for x in items if x["observed_model"]})
            obs_provs = sorted({x["observed_provider"] for x in items if x["observed_provider"]})
            cli_vers = sorted({x["cli_version"] for x in items if x["cli_version"]})
            med_ts = _median(ts_vals)
            med_dur = _median(dur_vals)
            rows.append(
                {
                    "date_utc": day,
                    "provider": provider,
                    "requested_model": req_model,
                    "n_probes": n,
                    "n_passed": k,
                    "pass_rate": f"{k / n:.4f}",
                    "wilson_low_95": f"{lo:.4f}",
                    "wilson_high_95": f"{hi:.4f}",
                    "refusal_rate": f"{ref / n:.4f}",
                    "median_thinking_share": f"{med_ts:.4f}" if med_ts is not None else "",
                    "median_duration_seconds": f"{med_dur:.3f}" if med_dur is not None else "",
                    "total_cost_usd": f"{cost:.6f}",
                    "observed_models": "|".join(obs_models),
                    "observed_providers": "|".join(obs_provs),
                    "cli_versions": "|".join(cli_vers),
                }
            )
        with self._lock, self.csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=DAILY_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def record_manual_report(self, report: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO manual_reports (
                    timestamp_utc, model_slug, model_family, provider_surface,
                    symptom_tags_json, severity, observed_model_hint,
                    prompt_size_bucket, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.get("timestamp_utc") or _now_utc_iso(),
                    report["model_slug"],
                    report["model_family"],
                    report["provider_surface"],
                    json.dumps(list(report.get("symptom_tags") or [])),
                    int(report["severity"]),
                    report.get("observed_model_hint"),
                    report.get("prompt_size_bucket"),
                    report.get("summary"),
                ),
            )
            return int(cur.lastrowid)

    def record_anonymous_trace(self, trace: dict[str, Any]) -> bool:
        """Insert a sanitized anonymous trace; returns False if dedup_hash already exists."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO anonymous_traces (
                    timestamp_utc, source_format, provider_surface,
                    requested_model, observed_model, observed_provider,
                    input_tokens, output_tokens, thinking_tokens, thinking_share,
                    duration_seconds, finish_reason, tool_calls_count,
                    cli_version, dedup_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.get("timestamp_utc") or _now_utc_iso(),
                    trace["source_format"],
                    trace["provider_surface"],
                    trace.get("requested_model"),
                    trace.get("observed_model"),
                    trace.get("observed_provider"),
                    trace.get("input_tokens"),
                    trace.get("output_tokens"),
                    trace.get("thinking_tokens"),
                    trace.get("thinking_share"),
                    trace.get("duration_seconds"),
                    trace.get("finish_reason"),
                    trace.get("tool_calls_count"),
                    trace.get("cli_version"),
                    trace["dedup_hash"],
                ),
            )
            return cur.rowcount == 1

    def get_community_summary(self, limit: int = 200) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rep_rows = conn.execute(
                "SELECT * FROM manual_reports ORDER BY timestamp_utc DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            rep_count = conn.execute("SELECT COUNT(*) FROM manual_reports").fetchone()[0]
            trace_rows = conn.execute(
                "SELECT * FROM anonymous_traces ORDER BY timestamp_utc DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            trace_count = conn.execute("SELECT COUNT(*) FROM anonymous_traces").fetchone()[0]
        reports = []
        for r in rep_rows:
            d = dict(r)
            d["symptom_tags"] = json.loads(d.pop("symptom_tags_json") or "[]")
            reports.append(d)
        traces = [dict(r) for r in trace_rows]
        return {
            "manual_reports_count": int(rep_count),
            "traces_count": int(trace_count),
            "manual_reports": reports,
            "traces": traces,
        }
