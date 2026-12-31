"""Tests at the Provider Adapter Seam (OpenRouter, agy CLI, Direct Gemini API)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from nerf_track.providers.agy import AgyProvider
from nerf_track.providers.catalog import MODEL_CATALOG, estimate_probe_cost_usd, list_catalog_by_family
from nerf_track.providers.gemini_api import GeminiApiProvider
from nerf_track.providers.openrouter import OpenRouterProvider
from nerf_track.suite.registry import get_tasks


def test_catalog_covers_all_requested_families_and_pricing() -> None:
    grouped = list_catalog_by_family()
    for fam in ("gemini", "qwen", "kimi", "claude", "chatgpt"):
        assert fam in grouped and len(grouped[fam]) >= 2
    assert "google/gemini-4-neon" in MODEL_CATALOG
    assert "google/gemini-4-hydrogen" in MODEL_CATALOG
    assert "google/gemini-helium" in MODEL_CATALOG
    cost = estimate_probe_cost_usd("google/gemini-4-neon", input_tokens=1_000_000, output_tokens=1_000_000)
    assert abs(cost - 18.0) < 1e-6


def test_openrouter_parses_reasoning_cost_provider_and_generation_backoff() -> None:
    gen_attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode())
            assert body["reasoning"] == {"effort": "low"}
            assert body["provider"] == {"only": ["google-ai-studio"]}
            assert request.headers.get("X-OpenRouter-Metadata") == "enabled"
            return httpx.Response(
                200,
                json={
                    "id": "gen-abc-123",
                    "model": "google/gemini-4-neon",
                    "provider": "google-ai-studio",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "FINAL_ANSWER: 213",
                                "reasoning": "Chinese remainder theorem...",
                                "refusal": None,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 100,
                        "total_tokens": 300,
                        "cost": 0.0021,
                        "completion_tokens_details": {"reasoning_tokens": 60},
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            )
        if request.url.path.endswith("/generation"):
            gen_attempts["count"] += 1
            if gen_attempts["count"] == 1:
                return httpx.Response(404, json={"error": "not ready"})
            return httpx.Response(
                200,
                json={
                    "data": {
                        "total_cost": 0.0023,
                        "provider_name": "google-ai-studio",
                        "upstream_id": "up-999",
                        "latency": 1200,
                        "generation_time": 950,
                        "native_tokens_reasoning": 64,
                    }
                },
            )
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenRouterProvider(
        api_key="test-key",
        http_client=client,
        provider_only=["google-ai-studio"],
        fetch_generation_details=True,
        sleep_fn=lambda _s: None,
    )
    task = get_tasks("solo_lean", suites=["reasoning"])[0]
    resp = adapter.run_task(task, model="google/gemini-4-neon", effort="low")

    assert resp.status == "SUCCESS"
    assert resp.generation_id == "gen-abc-123"
    assert resp.observed_provider == "google-ai-studio"
    assert resp.thinking_tokens == 64
    assert abs((resp.thinking_share or 0.0) - 0.64) < 1e-6
    assert abs((resp.cost_usd or 0.0) - 0.0023) < 1e-9
    assert gen_attempts["count"] == 2
    assert resp.model_mismatch is False


def test_openrouter_handles_tool_loop_and_reasoning_truncation() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "id": "gen-tool-1",
                    "model": "google/gemini-4-hydrogen",
                    "provider": "google-vertex",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc-1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "order.json"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140, "cost": 0.001},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "gen-tool-2",
                "model": "google/gemini-4-hydrogen",
                "provider": "google-vertex",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "FINAL_ANSWER: 420"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 150,
                    "completion_tokens": 200,
                    "total_tokens": 350,
                    "cost": 0.002,
                    "completion_tokens_details": {"reasoning_tokens": 195},
                },
            },
        )

    adapter = OpenRouterProvider(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        fetch_generation_details=False,
    )
    task = [t for t in get_tasks("daily", suites=["tool_use"]) if t.task_id == "tool_fixture_bug_hunt"][0]
    resp = adapter.run_task(task, model="google/gemini-4-hydrogen", effort="low")

    assert calls["n"] == 2
    assert len(resp.tool_calls) == 1
    assert resp.raw_metadata.get("reasoning_truncated") is True
    assert resp.text == "FINAL_ANSWER: 420"


def test_agy_provider_parses_stream_json_transcript_and_detects_backend_swap(tmp_path: Path) -> None:
    app_data = tmp_path / "agy-app"
    conv_id = "conv-swap-1"
    log_dir = app_data / "brain" / conv_id / ".system_generated" / "logs"
    log_dir.mkdir(parents=True)
    transcript_entry = {
        "step_index": 1,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "model": "gemini-4-neon-s",
        "input_tokens": 14800,
        "cache_read_tokens": 0,
        "output_tokens": 200,
        "response_id": "resp-swap-9",
        "content": "FINAL_ANSWER: 213",
    }
    (log_dir / "transcript_full.jsonl").write_text(json.dumps(transcript_entry) + "\n", encoding="utf-8")

    ndjson = "\n".join(
        [
            json.dumps({"event": "init", "conversation_id": conv_id, "init": {"model": "gemini-4-neon-xhigh"}}),
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": conv_id,
                        "status": "SUCCESS",
                        "response": "FINAL_ANSWER: 213\n",
                        "duration_seconds": 3.4,
                        "num_turns": 1,
                        "usage": {
                            "input_tokens": 14800,
                            "output_tokens": 200,
                            "thinking_tokens": 80,
                            "cache_read_tokens": 0,
                            "total_tokens": 15000,
                        },
                    },
                }
            ),
        ]
    )

    captured_cmd: list[str] = []

    def fake_runner(cmd: list[str], cwd: str, stdin_text: str | None, timeout: int) -> SimpleNamespace:
        captured_cmd.extend(cmd)
        if "--version" in cmd:
            return SimpleNamespace(returncode=0, stdout="1.6.7\n", stderr="")
        return SimpleNamespace(returncode=0, stdout=ndjson, stderr="")

    adapter = AgyProvider(app_data_dir=app_data, subprocess_runner=fake_runner)
    task = get_tasks("solo_lean", suites=["reasoning"])[0]
    resp = adapter.run_task(task, model="gemini-4-neon-xhigh")

    assert resp.cli_version == "1.6.7"
    assert resp.observed_model == "gemini-4-neon-s"
    assert resp.model_mismatch is True
    assert resp.thinking_tokens == 80
    assert resp.answer_tokens == 120
    assert abs((resp.thinking_share or 0.0) - 0.40) < 1e-6
    assert resp.response_id == "resp-swap-9"
    assert resp.cost_usd == 0.0


def test_gemini_api_provider_normalizes_tokens_and_block_reason() -> None:
    def fake_generate(model: str, contents: object, config: object) -> SimpleNamespace:
        return SimpleNamespace(
            model_version="gemini-4-neon-202612",
            response_id="gem-resp-1",
            text="FINAL_ANSWER: 213",
            candidates=[
                SimpleNamespace(
                    finish_reason=SimpleNamespace(name="SAFETY"),
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(thought=True, text="Thinking step..."),
                            SimpleNamespace(thought=False, text="FINAL_ANSWER: 213"),
                        ]
                    ),
                )
            ],
            prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name="SAFETY")),
            usage_metadata=SimpleNamespace(
                prompt_token_count=300,
                candidates_token_count=100,
                thoughts_token_count=150,
                cached_content_token_count=0,
                total_token_count=550,
            ),
        )

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
    adapter = GeminiApiProvider(api_key="fake", client=fake_client)
    task = get_tasks("solo_lean", suites=["reasoning"])[0]
    resp = adapter.run_task(task, model="gemini-4-neon", effort="high")

    assert resp.observed_model == "gemini-4-neon-202612"
    assert resp.thinking_tokens == 150
    assert resp.answer_tokens == 100
    assert resp.total_output_tokens == 250
    assert abs((resp.thinking_share or 0.0) - 0.60) < 1e-6
    assert resp.block_reason == "SAFETY"
    assert resp.finish_reason == "SAFETY"
    assert resp.thinking_text == "Thinking step..."
