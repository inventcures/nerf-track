"""Direct Gemini API adapter using google-genai SDK."""

from __future__ import annotations

import time
from typing import Any

from nerf_track.providers.base import ProviderResponse, execute_workspace_tool
from nerf_track.providers.catalog import estimate_probe_cost_usd
from nerf_track.suite.models import TaskSpec


def _enum_name(val: Any) -> str | None:
    if val is None:
        return None
    if hasattr(val, "name"):
        return str(val.name)
    return str(val)


class GeminiApiProvider:
    name = "gemini_api"

    def __init__(self, *, api_key: str, client: Any | None = None) -> None:
        self.api_key = api_key
        if client is not None:
            self._client = client
        else:
            from google import genai

            self._client = genai.Client(api_key=api_key)

    def run_task(
        self,
        task: TaskSpec,
        *,
        model: str = "gemini-4-neon",
        effort: str | None = "high",
    ) -> ProviderResponse:
        from google.genai import types

        t0 = time.monotonic()
        config_kwargs: dict[str, Any] = {"system_instruction": task.system_prompt}
        if effort:
            tl: Any = effort.lower()
            if hasattr(types, "ThinkingLevel") and hasattr(types.ThinkingLevel, effort.upper()):
                tl = getattr(types.ThinkingLevel, effort.upper())
            try:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=tl,
                    include_thoughts=True,
                )
            except Exception:
                config_kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)

        if task.tool_definitions:
            decls = [
                types.FunctionDeclaration(
                    name=td.name,
                    description=td.description,
                    parameters=td.parameters,
                )
                for td in task.tool_definitions
            ]
            config_kwargs["tools"] = [types.Tool(function_declarations=decls)]

        try:
            config = types.GenerateContentConfig(**config_kwargs)
        except Exception:
            config = config_kwargs

        contents: Any = task.prompt
        if task.tool_definitions:
            contents = [types.Content(role="user", parts=[types.Part.from_text(text=task.prompt)])]

        recorded_tools: list[dict[str, Any]] = []
        total_in = 0
        total_ans = 0
        total_think = 0
        total_cache = 0
        observed_model: str | None = None
        response_id: str | None = None
        finish_reason: str | None = None
        block_reason: str | None = None
        final_text = ""
        thinking_parts: list[str] = []
        turns = 0

        try:
            for turn in range(1, 7):
                turns = turn
                resp = self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                observed_model = getattr(resp, "model_version", None) or observed_model
                response_id = getattr(resp, "response_id", None) or response_id
                pf = getattr(resp, "prompt_feedback", None)
                if pf is not None and getattr(pf, "block_reason", None) is not None:
                    block_reason = _enum_name(pf.block_reason)

                um = getattr(resp, "usage_metadata", None)
                if um is not None:
                    total_in += int(getattr(um, "prompt_token_count", 0) or 0)
                    total_ans += int(getattr(um, "candidates_token_count", 0) or 0)
                    total_think += int(getattr(um, "thoughts_token_count", 0) or 0)
                    total_cache += int(getattr(um, "cached_content_token_count", 0) or 0)

                candidates = getattr(resp, "candidates", None) or []
                fn_calls = []
                if candidates:
                    cand = candidates[0]
                    finish_reason = _enum_name(getattr(cand, "finish_reason", None)) or finish_reason
                    content_obj = getattr(cand, "content", None)
                    parts = getattr(content_obj, "parts", None) or []
                    text_chunks: list[str] = []
                    for part in parts:
                        if getattr(part, "function_call", None) is not None:
                            fn_calls.append(part.function_call)
                        elif getattr(part, "thought", False):
                            if getattr(part, "text", None):
                                thinking_parts.append(str(part.text))
                        elif getattr(part, "text", None):
                            text_chunks.append(str(part.text))
                    if text_chunks:
                        final_text = "".join(text_chunks)
                elif getattr(resp, "text", None):
                    final_text = str(resp.text)

                if fn_calls and task.fixture_files and isinstance(contents, list) and turn < 6:
                    contents.append(candidates[0].content)
                    resp_parts = []
                    for fc in fn_calls:
                        t_name = str(getattr(fc, "name", ""))
                        args = dict(getattr(fc, "args", None) or {})
                        recorded_tools.append({"name": t_name, "arguments": args})
                        out = execute_workspace_tool(task.fixture_files, t_name, args)
                        resp_parts.append(
                            types.Part.from_function_response(name=t_name, response={"result": out})
                        )
                    contents.append(types.Content(role="user", parts=resp_parts))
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
                sdk_version="google-genai",
            )

        duration = time.monotonic() - t0
        total_out = total_ans + total_think
        thinking_share = (total_think / total_out) if total_out > 0 else None
        tps = (total_out / duration) if duration > 0 else None
        mismatch = bool(observed_model and not observed_model.lower().startswith(model.lower().split(":")[0]))
        catalog_slug = model if "/" in model else f"google/{model}"

        return ProviderResponse(
            provider=self.name,
            requested_model=model,
            requested_effort=effort,
            observed_model=observed_model,
            observed_provider="google-gemini-api",
            model_mismatch=mismatch,
            response_id=response_id,
            text=final_text,
            thinking_text="\n".join(thinking_parts),
            tool_calls=recorded_tools,
            input_tokens=total_in,
            answer_tokens=total_ans,
            thinking_tokens=total_think,
            total_output_tokens=total_out,
            cache_read_tokens=total_cache,
            total_tokens=total_in + total_out,
            thinking_share=thinking_share,
            cost_usd=estimate_probe_cost_usd(
                catalog_slug,
                input_tokens=total_in,
                output_tokens=total_out,
                cache_read_tokens=total_cache,
            ),
            duration_seconds=duration,
            tokens_per_second=tps,
            num_turns=turns,
            status="SUCCESS",
            finish_reason=finish_reason,
            block_reason=block_reason,
            sdk_version="google-genai",
        )
