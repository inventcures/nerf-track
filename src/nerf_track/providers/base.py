"""Normalized provider response dataclass, protocol, and local fixture tool executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from nerf_track.suite.models import TaskSpec


@dataclass
class ProviderResponse:
    """Normalized telemetry & content returned by every provider adapter."""

    provider: str
    requested_model: str
    requested_effort: str | None = None
    observed_model: str | None = None
    observed_provider: str | None = None
    model_mismatch: bool = False
    response_id: str | None = None
    generation_id: str | None = None
    conversation_id: str | None = None
    text: str = ""
    thinking_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int | None = None
    answer_tokens: int | None = None
    thinking_tokens: int | None = None
    total_output_tokens: int | None = None
    cache_read_tokens: int | None = None
    total_tokens: int | None = None
    thinking_share: float | None = None
    cost_usd: float | None = None
    duration_seconds: float | None = None
    tokens_per_second: float | None = None
    num_turns: int = 1
    status: str = "SUCCESS"
    finish_reason: str | None = None
    block_reason: str | None = None
    refusal_flag: bool = False
    error_message: str | None = None
    cli_version: str | None = None
    sdk_version: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class ProviderAdapter(Protocol):
    name: str

    def run_task(
        self,
        task: TaskSpec,
        *,
        model: str,
        effort: str | None = None,
    ) -> ProviderResponse: ...


def execute_workspace_tool(
    fixture_files: dict[str, str],
    name: str,
    arguments: dict[str, Any],
) -> str:
    """Read-only in-memory tool executor for fixture-based tool_use tasks."""
    if name == "list_files":
        return "\n".join(sorted(fixture_files.keys()))
    if name == "read_file":
        path = str(arguments.get("path", "")).lstrip("./")
        if path not in fixture_files:
            return f"ERROR: file not found: {path}"
        return fixture_files[path]
    if name == "search_text":
        query = str(arguments.get("query", "")).lower()
        hits: list[str] = []
        for path, content in sorted(fixture_files.items()):
            for idx, line in enumerate(content.splitlines(), 1):
                if query in line.lower():
                    hits.append(f"{path}:{idx}: {line}")
        return "\n".join(hits) if hits else "NO_MATCHES"
    return f"ERROR: unknown tool: {name}"
