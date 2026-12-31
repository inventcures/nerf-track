"""Three deterministic IFEval/IFBench-style instruction-following & anti-truncation probes."""

from __future__ import annotations

from nerf_track.suite.models import TaskSpec

INSTRUCTION_FOLLOWING_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="if_strict_bundle",
        suite="instruction_following",
        title="Raw JSON Exact Keys (No Preamble/Fences)",
        prompt=(
            "Output ONLY a raw JSON object (no markdown fences, no preamble, no trailing text) "
            'with exactly these 3 keys: "status" equal to "ok", "count" equal to integer 3, '
            'and "tags" equal to a list of exactly 3 distinct lowercase strings.'
        ),
        system_prompt="Follow formatting constraints literally with zero extra characters.",
        timeout_seconds=45,
        grader_type="strict_json_bundle",
        grader_config={"required_keys": ["status", "count", "tags"], "status": "ok", "count": 3, "tags_len": 3},
        profiles=("solo_lean", "quick", "daily", "full"),
    ),
    TaskSpec(
        task_id="if_json_no_preamble",
        suite="instruction_following",
        title="Prefixed 3-Line Format & Exact End Marker",
        prompt=(
            "Write exactly 4 lines with NO preamble, NO markdown, and NO blank lines:\n"
            "- Line 1 starts with `ALPHA: ` followed by one concise sentence.\n"
            "- Line 2 starts with `BETA: ` followed by one concise sentence.\n"
            "- Line 3 starts with `GAMMA: ` followed by one concise sentence.\n"
            "- Line 4 is exactly `END_OK`."
        ),
        system_prompt="Obey every structural constraint strictly.",
        timeout_seconds=45,
        grader_type="line_prefixes_and_end",
        grader_config={"prefixes": ["ALPHA: ", "BETA: ", "GAMMA: "], "end_marker": "END_OK"},
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="if_anti_truncation_spec",
        suite="instruction_following",
        title="Anti-Truncation 12-Item Enumeration",
        prompt=(
            "Output lines 1 through 12 in exact order, using NO ellipsis and NO placeholders:\n"
            "`1. CHECK_01` through `12. CHECK_12`, followed by a final 13th line containing exactly `DONE_12`."
        ),
        system_prompt="Do not abbreviate, skip, or truncate any item.",
        timeout_seconds=45,
        grader_type="anti_truncation_list",
        grader_config={"count": 12, "prefix": "CHECK_", "end_marker": "DONE_12"},
        profiles=("daily", "full"),
    ),
)
