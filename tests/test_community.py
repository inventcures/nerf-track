"""Tests at the Privacy Sanitizer Seam (nerf_track.community)."""

from __future__ import annotations

import json

from nerf_track.community.aggregation import aggregate_community_signals
from nerf_track.community.rate_limit import SlidingWindowRateLimiter
from nerf_track.community.sanitizer import sanitize_trace_payload, validate_manual_report


def test_manual_report_validates_and_scrubs_secrets_and_emails() -> None:
    report = validate_manual_report(
        {
            "model_slug": "google/gemini-4-neon",
            "provider_surface": "agy",
            "symptom_tags": ["thinking_drop", "long_context_cliff"],
            "severity": 4,
            "observed_model_hint": "gemini-4-neon-s",
            "prompt_size_bucket": ">100k",
            "summary": "Hit cliff! Contact me@example.com key=sk-or-v1-1234567890abcdef1234567890 and AIzaSyD1234567890abcdefghijklmno",
        }
    )
    assert report["model_family"] == "gemini"
    assert "me@example.com" not in report["summary"]
    assert "sk-or-v1-" not in report["summary"]
    assert "AIzaSyD" not in report["summary"]
    assert "[REDACTED]" in report["summary"]


def test_trace_sanitizer_strips_all_content_across_all_4_formats() -> None:
    secret = "SUPER_SECRET_PROPRIETARY_CODE_987654"
    secret_path = "/home/alice/secret-repo/auth.py"

    # 1. agy_transcript (JSONL)
    agy_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "type": "USER_INPUT",
                    "content": f"{secret} {secret_path} alice@corp.com",
                }
            ),
            json.dumps(
                {
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-31T05:56:23Z",
                    "model": "gemini-4-neon-s",
                    "input_tokens": 115000,
                    "output_tokens": 300,
                    "thinking": f"secret thought {secret}",
                    "content": f"secret answer {secret}",
                    "tool_calls": [{"name": "read_file", "args": {"Path": secret_path}}],
                    "response_id": "resp-secret-id",
                }
            ),
        ]
    )
    t1 = sanitize_trace_payload(agy_jsonl, source_format="auto")
    s1 = json.dumps(t1)
    assert secret not in s1 and secret_path not in s1 and "alice@corp.com" not in s1
    assert "resp-secret-id" not in s1
    assert t1["source_format"] == "agy_transcript"
    assert t1["observed_model"] == "gemini-4-neon-s"
    assert t1["input_tokens"] == 115000
    assert t1["tool_calls_count"] == 1
    assert len(t1["dedup_hash"]) == 64

    # 2. agy_json
    agy_json = json.dumps(
        {
            "conversation_id": "conv-private-uuid",
            "status": "SUCCESS",
            "response": secret,
            "duration_seconds": 3.2,
            "usage": {"input_tokens": 14000, "output_tokens": 100, "thinking_tokens": 45},
        }
    )
    t2 = sanitize_trace_payload(agy_json, source_format="auto")
    s2 = json.dumps(t2)
    assert secret not in s2 and "conv-private-uuid" not in s2
    assert t2["source_format"] == "agy_json"
    assert abs((t2["thinking_share"] or 0.0) - 0.45) < 1e-6

    # 3. openrouter_json
    or_json = json.dumps(
        {
            "id": "gen-secret-xyz",
            "model": "google/gemini-4-neon",
            "provider": "google-vertex",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": secret, "reasoning": secret},
                }
            ],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 120},
            },
        }
    )
    t3 = sanitize_trace_payload(or_json, source_format="auto")
    s3 = json.dumps(t3)
    assert secret not in s3 and "gen-secret-xyz" not in s3
    assert t3["source_format"] == "openrouter_json"
    assert t3["observed_provider"] == "google-vertex"
    assert abs((t3["thinking_share"] or 0.0) - 0.60) < 1e-6

    # 4. gemini_api_json
    gem_json = json.dumps(
        {
            "model_version": "gemini-4-neon-202612",
            "response_id": "gem-id-private",
            "text": secret,
            "usage_metadata": {
                "prompt_token_count": 400,
                "candidates_token_count": 80,
                "thoughts_token_count": 120,
            },
        }
    )
    t4 = sanitize_trace_payload(gem_json, source_format="auto")
    s4 = json.dumps(t4)
    assert secret not in s4 and "gem-id-private" not in s4
    assert t4["source_format"] == "gemini_api_json"
    assert t4["observed_model"] == "gemini-4-neon-202612"
    assert abs((t4["thinking_share"] or 0.0) - 0.60) < 1e-6


def test_community_aggregation_flags_low_sample_and_rate_limiter_enforces_cap() -> None:
    raw = {
        "manual_reports_count": 3,
        "traces_count": 2,
        "manual_reports": [
            {"timestamp_utc": "2026-12-31T08:00:00Z", "model_slug": "google/gemini-4-neon", "symptom_tags": ["thinking_drop"], "severity": 4},
            {"timestamp_utc": "2026-12-31T08:05:00Z", "model_slug": "google/gemini-4-neon", "symptom_tags": ["backend_swap"], "severity": 5},
            {"timestamp_utc": "2026-12-31T08:10:00Z", "model_slug": "google/gemini-4-neon", "symptom_tags": ["working_normally"], "severity": 1},
        ],
        "traces": [
            {"observed_model": "gemini-4-neon-s", "requested_model": "gemini-4-neon-xhigh", "thinking_share": 0.20, "input_tokens": 110000},
            {"observed_model": "gemini-4-neon-high", "requested_model": "gemini-4-neon-high", "thinking_share": 0.44, "input_tokens": 8000},
        ],
    }
    agg = aggregate_community_signals(raw)
    assert agg["low_sample"] is True
    assert agg["degradation_reports_count"] == 2
    assert agg["working_normally_count"] == 1
    assert agg["symptom_counts"]["thinking_drop"] == 1
    assert "gemini-4-neon-s" in agg["observed_trace_models"]

    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is False
    assert limiter.allow("5.6.7.8") is True
