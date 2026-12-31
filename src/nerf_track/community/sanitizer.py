"""Strict privacy sanitizer for anonymous traces and manual degradation reports.

Guaranteed invariants:
- Never retains prompt text, response text, thinking text, tool arguments, local file paths,
  emails, API keys, conversation IDs, or upstream request IDs.
- Emits deterministic SHA-256 `dedup_hash` over sanitized structural telemetry only.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from nerf_track.providers.catalog import infer_family

ALLOWED_SYMPTOMS: frozenset[str] = frozenset(
    {
        "thinking_drop",
        "backend_swap",
        "coding_regression",
        "laziness",
        "over_refusal",
        "long_context_cliff",
        "latency_spike",
        "working_normally",
    }
)

PROMPT_SIZE_BUCKETS: frozenset[str] = frozenset({"<8k", "8k-32k", "32k-100k", ">100k"})
ALLOWED_SURFACES: frozenset[str] = frozenset({"agy", "openrouter", "gemini_api", "web_ui", "other"})

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{16,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{12,}", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?:token|key|secret|password)=[^\s&]+", re.IGNORECASE),
]


def _scrub_text(text: str | None, max_len: int = 1000) -> str:
    if not text:
        return ""
    cleaned = str(text)
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned.strip()[:max_len]


def _dedup_hash(payload: dict[str, Any]) -> str:
    canon = json.dumps(
        {
            "source_format": payload.get("source_format"),
            "timestamp_utc": (payload.get("timestamp_utc") or "")[:19],
            "requested_model": payload.get("requested_model"),
            "observed_model": payload.get("observed_model"),
            "observed_provider": payload.get("observed_provider"),
            "input_tokens": payload.get("input_tokens"),
            "output_tokens": payload.get("output_tokens"),
            "thinking_tokens": payload.get("thinking_tokens"),
            "tool_calls_count": payload.get("tool_calls_count"),
            "duration_seconds": payload.get("duration_seconds"),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def validate_manual_report(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Report payload must be a JSON object.")
    model_slug = str(payload.get("model_slug") or "").strip()[:120]
    if not model_slug:
        raise ValueError("model_slug is required.")
    surface = str(payload.get("provider_surface") or "other").strip().lower()
    if surface not in ALLOWED_SURFACES:
        surface = "other"
    raw_tags = payload.get("symptom_tags") or []
    if not isinstance(raw_tags, list):
        raise ValueError("symptom_tags must be a list.")
    tags = sorted({str(t).strip().lower() for t in raw_tags if str(t).strip().lower() in ALLOWED_SYMPTOMS})
    if not tags:
        raise ValueError(f"At least one valid symptom tag is required: {sorted(ALLOWED_SYMPTOMS)}")
    try:
        severity = int(payload.get("severity", 3))
    except (TypeError, ValueError) as exc:
        raise ValueError("severity must be an integer 1..5.") from exc
    severity = max(1, min(5, severity))
    bucket = str(payload.get("prompt_size_bucket") or "").strip()
    if bucket and bucket not in PROMPT_SIZE_BUCKETS:
        bucket = ""
    hint = _scrub_text(payload.get("observed_model_hint"), max_len=80) or None
    summary = _scrub_text(payload.get("summary"), max_len=1000)
    ts = str(payload.get("timestamp_utc") or "").strip() or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "timestamp_utc": ts,
        "model_slug": model_slug,
        "model_family": infer_family(model_slug),
        "provider_surface": surface,
        "symptom_tags": tags,
        "severity": severity,
        "observed_model_hint": hint,
        "prompt_size_bucket": bucket or None,
        "summary": summary,
    }


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def sanitize_trace_payload(
    raw_payload: str | dict[str, Any],
    *,
    source_format: str = "auto",
    requested_model_override: str | None = None,
    cli_version: str | None = None,
) -> dict[str, Any]:
    """Strip all sensitive content and return only structural telemetry + dedup_hash."""
    raw_text = raw_payload if isinstance(raw_payload, str) else json.dumps(raw_payload)
    if len(raw_text) > 2_000_000:
        raise ValueError("Trace payload exceeds 2 MB limit.")

    parsed_obj: dict[str, Any] | None = None
    jsonl_events: list[dict[str, Any]] = []
    if isinstance(raw_payload, dict):
        parsed_obj = raw_payload
    else:
        stripped = raw_text.strip()
        if not stripped:
            raise ValueError("Empty trace payload.")
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed_obj = obj
        except json.JSONDecodeError:
            pass
        if parsed_obj is None:
            for line in stripped.splitlines():
                ln = line.strip()
                if not ln:
                    continue
                item = json.loads(ln)
                if isinstance(item, dict):
                    jsonl_events.append(item)

    fmt = source_format.lower().strip()
    if fmt == "auto":
        if jsonl_events or (parsed_obj and parsed_obj.get("type") in {"PLANNER_RESPONSE", "USER_INPUT"}):
            fmt = "agy_transcript"
        elif parsed_obj and "usage_metadata" in parsed_obj:
            fmt = "gemini_api_json"
        elif parsed_obj and "choices" in parsed_obj:
            fmt = "openrouter_json"
        elif parsed_obj and "usage" in parsed_obj:
            fmt = "agy_json"
        else:
            raise ValueError("Could not auto-detect trace format (expected agy_transcript, agy_json, openrouter_json, or gemini_api_json).")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: dict[str, Any] = {
        "timestamp_utc": now_iso,
        "source_format": fmt,
        "provider_surface": "other",
        "requested_model": _scrub_text(requested_model_override, 80) or None,
        "observed_model": None,
        "observed_provider": None,
        "input_tokens": None,
        "output_tokens": None,
        "thinking_tokens": None,
        "thinking_share": None,
        "duration_seconds": None,
        "finish_reason": None,
        "tool_calls_count": 0,
        "cli_version": _scrub_text(cli_version, 40) or None,
    }

    if fmt == "agy_transcript":
        events = jsonl_events if jsonl_events else ([parsed_obj] if parsed_obj else [])
        planner = [e for e in events if e.get("type") == "PLANNER_RESPONSE"]
        if not planner:
            raise ValueError("agy_transcript contains no PLANNER_RESPONSE events.")
        last = planner[-1]
        in_tok = _safe_int(last.get("input_tokens"))
        out_tok = _safe_int(last.get("output_tokens"))
        think_tok = _safe_int(last.get("thinking_tokens"))
        out.update(
            {
                "timestamp_utc": str(last.get("created_at") or now_iso),
                "provider_surface": "agy",
                "observed_model": _scrub_text(last.get("model"), 80) or None,
                "observed_provider": "google-antigravity",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thinking_tokens": think_tok,
                "thinking_share": (think_tok / out_tok) if (think_tok is not None and out_tok and out_tok > 0) else None,
                "tool_calls_count": sum(len(e.get("tool_calls") or []) for e in planner),
            }
        )
    elif fmt == "agy_json":
        obj = parsed_obj or {}
        usage = obj.get("usage") or {}
        in_tok = _safe_int(usage.get("input_tokens"))
        out_tok = _safe_int(usage.get("output_tokens"))
        think_tok = _safe_int(usage.get("thinking_tokens"))
        out.update(
            {
                "provider_surface": "agy",
                "observed_provider": "google-antigravity",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "thinking_tokens": think_tok,
                "thinking_share": (think_tok / out_tok) if (think_tok is not None and out_tok and out_tok > 0) else None,
                "duration_seconds": _safe_float(obj.get("duration_seconds")),
                "finish_reason": _scrub_text(obj.get("finished_reason") or obj.get("status"), 40) or None,
            }
        )
    elif fmt == "openrouter_json":
        obj = parsed_obj or {}
        usage = obj.get("usage") or {}
        c_det = usage.get("completion_tokens_details") or {}
        in_tok = _safe_int(usage.get("prompt_tokens"))
        comp_tok = _safe_int(usage.get("completion_tokens"))
        think_tok = _safe_int(c_det.get("reasoning_tokens"))
        norm_out = None
        if comp_tok is not None:
            norm_out = comp_tok if (think_tok is None or think_tok <= comp_tok) else comp_tok + think_tok
        choice = (obj.get("choices") or [{}])[0] if isinstance(obj.get("choices"), list) else {}
        out.update(
            {
                "provider_surface": "openrouter",
                "observed_model": _scrub_text(obj.get("model"), 80) or None,
                "observed_provider": _scrub_text(obj.get("provider"), 80) or None,
                "input_tokens": in_tok,
                "output_tokens": norm_out,
                "thinking_tokens": think_tok,
                "thinking_share": (think_tok / norm_out) if (think_tok is not None and norm_out and norm_out > 0) else None,
                "finish_reason": _scrub_text(choice.get("finish_reason"), 40) or None,
                "tool_calls_count": len(((choice.get("message") or {}).get("tool_calls") or [])),
            }
        )
    elif fmt == "gemini_api_json":
        obj = parsed_obj or {}
        um = obj.get("usage_metadata") or {}
        in_tok = _safe_int(um.get("prompt_token_count"))
        ans_tok = _safe_int(um.get("candidates_token_count")) or 0
        think_tok = _safe_int(um.get("thoughts_token_count")) or 0
        total_out = ans_tok + think_tok
        out.update(
            {
                "provider_surface": "gemini_api",
                "observed_model": _scrub_text(obj.get("model_version"), 80) or None,
                "observed_provider": "google-gemini-api",
                "input_tokens": in_tok,
                "output_tokens": total_out,
                "thinking_tokens": think_tok,
                "thinking_share": (think_tok / total_out) if total_out > 0 else None,
                "finish_reason": _scrub_text(obj.get("finish_reason"), 40) or None,
            }
        )
    else:
        raise ValueError(f"Unsupported source_format: {fmt}")

    out["dedup_hash"] = _dedup_hash(out)
    return out
