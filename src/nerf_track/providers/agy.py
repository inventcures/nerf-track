"""Antigravity CLI (`agy`) adapter parsing stream-json NDJSON and transcript_full.jsonl."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nerf_track.providers.base import ProviderResponse
from nerf_track.suite.models import TaskSpec

EFFORT_SUFFIXES = ("-none", "-minimal", "-low", "-medium", "-high", "-xhigh", "-max")


def _default_subprocess_runner(
    cmd: list[str],
    cwd: str,
    stdin_text: str | None,
    timeout: int,
) -> SimpleNamespace:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def _model_matches(requested: str, observed: str | None) -> bool:
    if not observed:
        return True
    req = requested.strip().lower()
    obs = observed.strip().lower()
    if obs == req:
        return True
    # Allow explicit effort-stripped match only if no unexpected variant suffix (e.g. "-s") appears
    for sfx in EFFORT_SUFFIXES:
        if req.endswith(sfx):
            base = req[: -len(sfx)]
            if obs == base:
                return True
            if obs.startswith(base + "-") and any(obs.endswith(es) for es in EFFORT_SUFFIXES):
                return True
    return False


class AgyProvider:
    name = "agy"

    def __init__(
        self,
        *,
        binary: str = "agy",
        app_data_dir: Path | str | None = None,
        subprocess_runner: Callable[[list[str], str, str | None, int], Any] | None = None,
        strict_cli_version: str | None = None,
    ) -> None:
        self.binary = binary
        env_app_data = os.environ.get("AGY_APP_DATA_DIR")
        self.app_data_dir = (
            Path(app_data_dir)
            if app_data_dir
            else (Path(env_app_data) if env_app_data else Path.home() / ".gemini" / "antigravity-cli")
        )
        self._runner = subprocess_runner or _default_subprocess_runner
        self.strict_cli_version = strict_cli_version
        self._cached_version: str | None = None

    def get_cli_version(self) -> str | None:
        if self._cached_version is not None:
            return self._cached_version
        try:
            res = self._runner([self.binary, "--version"], str(Path.cwd()), None, 15)
            if res.returncode == 0:
                ver = (res.stdout or "").strip().splitlines()[0].strip()
                self._cached_version = ver
                return ver
        except Exception:
            return None
        return None

    def _read_transcript(self, conversation_id: str | None) -> dict[str, Any]:
        if not conversation_id:
            return {}
        path = self.app_data_dir / "brain" / conversation_id / ".system_generated" / "logs" / "transcript_full.jsonl"
        for _ in range(5):
            if path.exists():
                break
            time.sleep(0.2)
        if not path.exists():
            return {}
        observed_model: str | None = None
        response_id: str | None = None
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("type") == "PLANNER_RESPONSE":
                    if obj.get("model"):
                        observed_model = str(obj["model"])
                    if obj.get("response_id"):
                        response_id = str(obj["response_id"])
                    if obj.get("thinking"):
                        thinking_parts.append(str(obj["thinking"]))
                    for tc in obj.get("tool_calls") or []:
                        if isinstance(tc, dict):
                            tool_calls.append(
                                {
                                    "name": tc.get("name", ""),
                                    "arguments": tc.get("args") or tc.get("arguments") or {},
                                }
                            )
        except Exception:
            return {}
        return {
            "observed_model": observed_model,
            "response_id": response_id,
            "thinking_text": "\n".join(thinking_parts),
            "tool_calls": tool_calls,
        }

    def run_task(
        self,
        task: TaskSpec,
        *,
        model: str = "gemini-4-neon-high",
        effort: str | None = None,
    ) -> ProviderResponse:
        cli_ver = self.get_cli_version()
        if self.strict_cli_version and cli_ver and cli_ver != self.strict_cli_version:
            return ProviderResponse(
                provider=self.name,
                requested_model=model,
                requested_effort=effort,
                status="ERROR",
                error_message=f"CLI version drift: expected {self.strict_cli_version}, got {cli_ver}",
                cli_version=cli_ver,
            )

        full_prompt = f"{task.system_prompt}\n\n{task.prompt}" if task.system_prompt else task.prompt
        use_stdin = len(full_prompt.encode("utf-8")) > 32_000
        timeout_s = max(30, int(task.timeout_seconds))

        cmd = [
            self.binary,
            "--model",
            model,
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        if effort and not any(model.endswith(sfx) for sfx in EFFORT_SUFFIXES):
            cmd.extend(["--effort", effort])

        stdin_payload: str | None = None
        if use_stdin:
            cmd.extend(["--input-format", "stream-json"])
            stdin_payload = json.dumps({"event": "user", "message": {"content": full_prompt}}) + "\n"
        else:
            cmd.extend(["-p", full_prompt])

        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="nerf-track-agy-") as tmp_dir:
            for rel_path, content in task.fixture_files.items():
                dest = Path(tmp_dir) / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            try:
                proc = self._runner(cmd, tmp_dir, stdin_payload, timeout_s + 30)
            except Exception as exc:
                return ProviderResponse(
                    provider=self.name,
                    requested_model=model,
                    requested_effort=effort,
                    status="ERROR",
                    error_message=str(exc),
                    duration_seconds=time.monotonic() - t0,
                    cli_version=cli_ver,
                )

        wall_duration = time.monotonic() - t0
        conversation_id: str | None = None
        result_obj: dict[str, Any] = {}
        init_model: str | None = None
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "init":
                conversation_id = ev.get("conversation_id") or conversation_id
                init_model = (ev.get("init") or {}).get("model") or init_model
            elif ev.get("event") == "result":
                result_obj = ev.get("result") or {}
                conversation_id = result_obj.get("conversation_id") or conversation_id

        if proc.returncode != 0 and not result_obj:
            return ProviderResponse(
                provider=self.name,
                requested_model=model,
                requested_effort=effort,
                conversation_id=conversation_id,
                status="ERROR",
                error_message=(proc.stderr or proc.stdout or f"exit_{proc.returncode}")[:400],
                duration_seconds=wall_duration,
                cli_version=cli_ver,
            )

        transcript = self._read_transcript(conversation_id)
        observed_model = transcript.get("observed_model") or init_model
        usage = result_obj.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        think_tok = int(usage.get("thinking_tokens") or 0)
        cache_tok = int(usage.get("cache_read_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        # Verified agy 1.6.7 accounting: output_tokens includes thinking_tokens
        answer_tok = max(0, out_tok - think_tok)
        thinking_share = (think_tok / out_tok) if out_tok > 0 else None
        duration = float(result_obj.get("duration_seconds") or wall_duration)
        tps = (out_tok / duration) if duration > 0 else None

        return ProviderResponse(
            provider=self.name,
            requested_model=model,
            requested_effort=effort,
            observed_model=observed_model,
            observed_provider="google-antigravity",
            model_mismatch=not _model_matches(model, observed_model),
            response_id=transcript.get("response_id"),
            conversation_id=conversation_id,
            text=str(result_obj.get("response") or ""),
            thinking_text=str(transcript.get("thinking_text") or ""),
            tool_calls=list(transcript.get("tool_calls") or []),
            input_tokens=in_tok,
            answer_tokens=answer_tok,
            thinking_tokens=think_tok,
            total_output_tokens=out_tok,
            cache_read_tokens=cache_tok,
            total_tokens=total_tok,
            thinking_share=thinking_share,
            cost_usd=0.0,  # Included in Gemini Ultra / Antigravity subscription
            duration_seconds=duration,
            tokens_per_second=tps,
            num_turns=int(result_obj.get("num_turns") or 1),
            status=str(result_obj.get("status") or ("SUCCESS" if proc.returncode == 0 else "ERROR")),
            finish_reason=result_obj.get("finished_reason") or result_obj.get("finish_reason"),
            error_message=result_obj.get("error"),
            cli_version=cli_ver,
            sdk_version=f"agy-{cli_ver}" if cli_ver else "agy",
            raw_metadata={"stdin_transport": use_stdin, "init_model": init_model},
        )
