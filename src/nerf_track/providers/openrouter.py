"""OpenRouter adapter supporting reasoning, provider routing, tool loops, and generation lookup."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from nerf_track.providers.base import ProviderResponse, execute_workspace_tool
from nerf_track.providers.catalog import estimate_probe_cost_usd
from nerf_track.suite.models import TaskSpec

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _normalize_model_mismatch(requested: str, observed: str | None) -> bool:
    if not observed:
        return False
    req = requested.split(":", 1)[0].strip().lower()
    obs = observed.strip().lower()
    if obs == req or obs.startswith(req):
        return False
    # Allow provider-stripped prefix (e.g. "gemini-4-neon" vs "google/gemini-4-neon")
    req_short = req.split("/")[-1]
    obs_short = obs.split("/")[-1]
    return not (obs_short == req_short or obs_short.startswith(req_short))


class OpenRouterProvider:
    name = "openrouter"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = OPENROUTER_BASE_URL,
        http_client: httpx.Client | None = None,
        provider_order: list[str] | None = None,
        provider_only: list[str] | None = None,
        allow_fallbacks: bool | None = None,
        fetch_generation_details: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        referer: str = "https://github.com/inventcures/nerf-track",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(timeout=180.0)
        self.provider_order = provider_order
        self.provider_only = provider_only
        self.allow_fallbacks = allow_fallbacks
        self.fetch_generation_details = fetch_generation_details
        self._sleep = sleep_fn
        self.referer = referer

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.referer,
            "X-Title": "nerf-track",
            "X-OpenRouter-Metadata": "enabled",
        }

    def _fetch_generation(self, gen_id: str) -> dict[str, Any] | None:
        if not gen_id or not self.fetch_generation_details:
            return None
        delays = [0.5, 1.5, 3.0]
        for attempt, delay in enumerate(delays):
            try:
                r = self._client.get(
                    f"{self.base_url}/generation",
                    params={"id": gen_id},
                    headers=self._headers(),
                    timeout=20.0,
                )
            except httpx.HTTPError:
                return None
            if r.status_code == 200:
                payload = r.json()
                return payload.get("data") if isinstance(payload, dict) else None
            if r.status_code == 404 and attempt < len(delays) - 1:
                self._sleep(delay)
                continue
            return None
        return None

    def run_task(
        self,
        task: TaskSpec,
        *,
        model: str,
        effort: str | None = "low",
    ) -> ProviderResponse:
        t0 = time.monotonic()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.prompt},
        ]
        tools_payload = None
        if task.tool_definitions:
            tools_payload = [
                {
                    "type": "function",
                    "function": {
                        "name": td.name,
                        "description": td.description,
                        "parameters": td.parameters,
                    },
                }
                for td in task.tool_definitions
            ]

        provider_cfg: dict[str, Any] = {}
        if self.provider_order:
            provider_cfg["order"] = list(self.provider_order)
        if self.provider_only:
            provider_cfg["only"] = list(self.provider_only)
        if self.allow_fallbacks is not None:
            provider_cfg["allow_fallbacks"] = self.allow_fallbacks

        max_tokens = 4096 if effort in (None, "low", "minimal", "none") else 8192
        recorded_tool_calls: list[dict[str, Any]] = []
        total_in = 0
        total_out = 0
        total_reason = 0
        total_cache = 0
        total_cost = 0.0
        has_cost = False
        last_gen_id: str | None = None
        observed_model: str | None = None
        observed_provider: str | None = None
        finish_reason: str | None = None
        refusal_flag = False
        final_text = ""
        thinking_text = ""
        raw_meta: dict[str, Any] = {}
        turns = 0

        try:
            for turn in range(1, 7):
                turns = turn
                body: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                }
                if effort:
                    body["reasoning"] = {"effort": effort}
                if tools_payload:
                    body["tools"] = tools_payload
                if provider_cfg:
                    body["provider"] = provider_cfg

                resp = self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=body,
                    timeout=float(task.timeout_seconds),
                )
                if resp.status_code >= 400:
                    return ProviderResponse(
                        provider=self.name,
                        requested_model=model,
                        requested_effort=effort,
                        status="ERROR",
                        error_message=f"HTTP {resp.status_code}: {resp.text[:400]}",
                        duration_seconds=time.monotonic() - t0,
                        sdk_version="openrouter-http",
                    )
                data = resp.json()
                last_gen_id = data.get("id") or last_gen_id
                observed_model = data.get("model") or observed_model
                observed_provider = data.get("provider") or observed_provider
                if "openrouter_metadata" in data:
                    raw_meta["openrouter_metadata"] = data["openrouter_metadata"]

                usage = data.get("usage") or {}
                total_in += int(usage.get("prompt_tokens") or 0)
                comp_toks = int(usage.get("completion_tokens") or 0)
                total_out += comp_toks
                c_det = usage.get("completion_tokens_details") or {}
                p_det = usage.get("prompt_tokens_details") or {}
                turn_reason = int(c_det.get("reasoning_tokens") or 0)
                total_reason += turn_reason
                total_cache += int(p_det.get("cached_tokens") or 0)
                if usage.get("cost") is not None:
                    total_cost += float(usage["cost"])
                    has_cost = True

                choice = (data.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                if finish_reason == "length" and comp_toks > 0 and (turn_reason / comp_toks) >= 0.85:
                    raw_meta["reasoning_truncated"] = True
                msg = choice.get("message") or {}
                if msg.get("refusal"):
                    refusal_flag = True
                    final_text = str(msg["refusal"])
                    break
                if msg.get("reasoning"):
                    thinking_text += str(msg["reasoning"])
                content = msg.get("content")
                if isinstance(content, str):
                    final_text = content
                elif isinstance(content, list):
                    final_text = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))

                tcs = msg.get("tool_calls") or []
                if tcs and task.fixture_files and turn < 6:
                    messages.append(msg)
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name", ""))
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except json.JSONDecodeError:
                            args = {}
                        recorded_tool_calls.append({"name": t_name, "arguments": args})
                        tool_out = execute_workspace_tool(task.fixture_files, t_name, args)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"tc-{turn}"),
                                "content": tool_out,
                            }
                        )
                    continue
                break
        except Exception as exc:
            return ProviderResponse(
                provider=self.name,
                requested_model=model,
                requested_effort=effort,
                status="ERROR",
                error_message=str(exc),
                duration_seconds=time.monotonic() - t0,
                sdk_version="openrouter-http",
            )

        duration = time.monotonic() - t0

        # Enrich final generation via authoritative /api/v1/generation?id=... when enabled
        if last_gen_id and self.fetch_generation_details:
            gen_data = self._fetch_generation(last_gen_id)
            if gen_data:
                raw_meta["generation"] = gen_data
                if gen_data.get("provider_name"):
                    observed_provider = str(gen_data["provider_name"])
                if gen_data.get("upstream_id"):
                    raw_meta["upstream_id"] = gen_data["upstream_id"]
                if gen_data.get("total_cost") is not None and turns == 1:
                    total_cost = float(gen_data["total_cost"])
                    has_cost = True
                if gen_data.get("native_tokens_reasoning") is not None and turns == 1:
                    total_reason = int(gen_data["native_tokens_reasoning"])
                if gen_data.get("latency") is not None:
                    raw_meta["provider_latency_ms"] = gen_data["latency"]
                if gen_data.get("generation_time") is not None:
                    raw_meta["generation_time_ms"] = gen_data["generation_time"]

        # Normalize token accounting (handle OpenRouter endpoints where reasoning <= completion vs additive)
        norm_total_out = total_out if total_reason <= total_out else (total_out + total_reason)
        answer_tokens = max(0, norm_total_out - total_reason)
        thinking_share = (total_reason / norm_total_out) if norm_total_out > 0 else None
        tps = (norm_total_out / duration) if duration > 0 else None

        if finish_reason == "length" and norm_total_out > 0 and (total_reason / norm_total_out) >= 0.85:
            raw_meta["reasoning_truncated"] = True

        cost = (
            total_cost
            if has_cost
            else estimate_probe_cost_usd(
                model,
                input_tokens=total_in,
                output_tokens=norm_total_out,
                cache_read_tokens=total_cache,
            )
        )

        return ProviderResponse(
            provider=self.name,
            requested_model=model,
            requested_effort=effort,
            observed_model=observed_model,
            observed_provider=observed_provider,
            model_mismatch=_normalize_model_mismatch(model, observed_model),
            response_id=last_gen_id,
            generation_id=last_gen_id,
            text=final_text,
            thinking_text=thinking_text,
            tool_calls=recorded_tool_calls,
            input_tokens=total_in,
            answer_tokens=answer_tokens,
            thinking_tokens=total_reason,
            total_output_tokens=norm_total_out,
            cache_read_tokens=total_cache,
            total_tokens=total_in + norm_total_out,
            thinking_share=thinking_share,
            cost_usd=cost,
            duration_seconds=duration,
            tokens_per_second=tps,
            num_turns=turns,
            status="SUCCESS",
            finish_reason=finish_reason,
            refusal_flag=refusal_flag,
            sdk_version="openrouter-http",
            raw_metadata=raw_meta,
        )
