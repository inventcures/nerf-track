"""Canonical task registry and SHA-256 panel hash locking."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from nerf_track.suite.coding import CODING_TASKS
from nerf_track.suite.instruction_following import INSTRUCTION_FOLLOWING_TASKS
from nerf_track.suite.long_context import LONG_CONTEXT_TASKS
from nerf_track.suite.medical import MEDICAL_TASKS
from nerf_track.suite.models import TaskSpec
from nerf_track.suite.reasoning import REASONING_TASKS
from nerf_track.suite.refusal_canary import REFUSAL_CANARY_TASKS
from nerf_track.suite.tool_use import TOOL_USE_TASKS

ALL_TASKS: tuple[TaskSpec, ...] = (
    CODING_TASKS
    + REASONING_TASKS
    + TOOL_USE_TASKS
    + LONG_CONTEXT_TASKS
    + REFUSAL_CANARY_TASKS
    + INSTRUCTION_FOLLOWING_TASKS
    + MEDICAL_TASKS
)

VALID_PROFILES = ("solo_lean", "quick", "daily", "full", "cliff", "medical_lean", "medical")


def get_tasks(
    profile: str = "solo_lean",
    *,
    suites: Sequence[str] | None = None,
    skip_long_context: bool = False,
) -> list[TaskSpec]:
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Expected one of {VALID_PROFILES}")
    suite_filter = set(suites) if suites else None
    out: list[TaskSpec] = []
    for task in ALL_TASKS:
        if profile not in task.profiles:
            continue
        if suite_filter and task.suite not in suite_filter:
            continue
        if skip_long_context and task.suite == "long_context":
            continue
        out.append(task)
    return out


def compute_panel_sha256(tasks: Sequence[TaskSpec]) -> str:
    canonical = [
        {
            "task_id": t.task_id,
            "suite": t.suite,
            "prompt": t.prompt,
            "system_prompt": t.system_prompt,
            "grader_type": t.grader_type,
            "grader_config": t.grader_config,
            "fixture_files": t.fixture_files,
        }
        for t in sorted(tasks, key=lambda x: x.task_id)
    ]
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
