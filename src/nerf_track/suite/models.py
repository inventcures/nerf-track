"""Dataclasses defining probe tasks, tool definitions, and deterministic grades."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolDef:
    """Provider-agnostic tool definition for native function-calling adapters."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class TaskSpec:
    """Immutable specification of a single longitudinal probe task."""

    task_id: str
    suite: str
    title: str
    prompt: str
    system_prompt: str
    timeout_seconds: int
    grader_type: str
    grader_config: dict[str, Any]
    reference_solution: str | None = None
    fixture_files: dict[str, str] = field(default_factory=dict)
    tool_definitions: tuple[ToolDef, ...] = ()
    profiles: tuple[str, ...] = ("daily", "full")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradeResult:
    """Deterministic grading outcome for a single probe execution."""

    passed: bool
    score: float
    refused: bool
    details: dict[str, Any] = field(default_factory=dict)
