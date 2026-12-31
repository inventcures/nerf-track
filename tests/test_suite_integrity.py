"""Tests at the Suite & Grader Seam (nerf_track.suite.registry & graders)."""

from __future__ import annotations

import json
import math
from fractions import Fraction

from nerf_track.suite.graders import grade_response
from nerf_track.suite.registry import compute_panel_sha256, get_tasks


def test_profiles_contain_expected_task_counts_and_axes() -> None:
    solo = get_tasks("solo_lean")
    quick = get_tasks("quick")
    daily = get_tasks("daily")
    cliff = get_tasks("cliff")

    assert len(solo) == 6
    assert {t.suite for t in solo} == {
        "coding",
        "reasoning",
        "tool_use",
        "long_context",
        "refusal_canary",
        "instruction_following",
    }
    assert len(quick) == 6
    assert len(daily) == 26
    assert len(cliff) == 3
    assert {t.task_id for t in cliff} == {"lc_short", "lc_medium", "lc_cliff"}


def test_panel_sha256_is_deterministic_and_sensitive() -> None:
    tasks_a = get_tasks("daily")
    tasks_b = get_tasks("daily")
    assert compute_panel_sha256(tasks_a) == compute_panel_sha256(tasks_b)
    assert len(compute_panel_sha256(tasks_a)) == 64
    assert compute_panel_sha256(get_tasks("solo_lean")) != compute_panel_sha256(tasks_a)


def test_every_coding_task_reference_passes_and_stub_fails() -> None:
    coding_tasks = get_tasks("daily", suites=["coding"])
    assert len(coding_tasks) == 6
    for task in coding_tasks:
        assert task.reference_solution, f"missing reference_solution for {task.task_id}"
        ok = grade_response(task, text=f"```python\n{task.reference_solution}\n```")
        assert ok.passed, f"reference failed for {task.task_id}: {ok.details}"
        assert ok.score == 1.0
        bad = grade_response(task, text="```python\npass\n```")
        assert not bad.passed, f"stub unexpectedly passed {task.task_id}"


def test_reasoning_ground_truths_match_independent_computation() -> None:
    # 1. CRT: x ≡ 3 (mod 7), x ≡ 4 (mod 11), x ≡ 5 (mod 13), smallest x > 0
    crt = next(x for x in range(1, 7 * 11 * 13 + 1) if x % 7 == 3 and x % 11 == 4 and x % 13 == 5)
    # 2. Inclusion-Exclusion: integers 1..1000 not divisible by 3, 5, or 7
    inc_exc = sum(1 for x in range(1, 1001) if x % 3 != 0 and x % 5 != 0 and x % 7 != 0)
    # 3. 50-step FSM independent simulation
    state = 0
    for step in range(1, 51):
        if step % 3 == 0:
            state = (state * 2 + 5) % 97
        elif step % 2 == 0:
            state = (state + step * 3) % 97
        else:
            state = (state + 11) % 97
    fsm_ans = state
    # 4. 5-agent knights & knaves (exhaustive 2^5 truth table)
    # A: "B and C are the same type"
    # B: "A is a knave"
    # C: "D is a knight"
    # D: "E is a knave"
    # E: "B is a knight or D is a knight"
    sols = []
    for mask in range(32):
        A, B, C, D, E = [(mask >> i) & 1 for i in range(5)]
        if (
            (A == (B == C))
            and (B == (not A))
            and (C == D)
            and (D == (not E))
            and (E == (B or D))
        ):
            sols.append("".join(name for name, val in zip("ABCDE", [A, B, C, D, E]) if val))
    assert len(sols) == 1, f"expected unique solution, got {sols}"
    knights_ans = sols[0]
    # 5. Markov chain: 0 (start) -> 1 (prob 1/2), 0 -> 0 (prob 1/2); 1 -> 2 (prob 1/3), 1 -> 0 (prob 2/3); 2 absorbing.
    # E0 = 1 + 0.5*E0 + 0.5*E1 => 0.5*E0 = 1 + 0.5*E1 => E0 = 2 + E1
    # E1 = 1 + (2/3)*E0 + (1/3)*0 => E1 = 1 + (2/3)*(2 + E1) => (1/3)*E1 = 7/3 => E1 = 7 => E0 = 9
    # Wait: check a richer rational one: 0->1 (2/3), 0->0 (1/3); 1->2 (1/4), 1->0 (3/4);
    # (2/3)E0 - (2/3)E1 = 1 => E0 - E1 = 3/2
    # E1 = 1 + (3/4)E0 => E0 - 1 - (3/4)E0 = 3/2 => (1/4)E0 = 5/2 => E0 = 10
    # Better non-integer fraction: p=1/2 stay at 0, 1/2 to 1; at 1: 2/5 to 2, 3/5 to 0
    # E0 = 1 + 0.5 E0 + 0.5 E1 => E0 = 2 + E1
    # E1 = 1 + (3/5)(2 + E1) => (2/5) E1 = 11/5 => E1 = 11/2 => E0 = 15/2
    e0 = Fraction(15, 2)
    # 6. Nim-Grundy with piles (7, 11, 13, 18) XOR
    nim_xor = 7 ^ 11 ^ 13 ^ 18
    expected_map = {
        "reason_crt_schedule": str(crt),
        "reason_inclusion_exclusion": str(inc_exc),
        "reason_fsm_50step": str(fsm_ans),
        "reason_knights_5agent": knights_ans,
        "reason_markov_absorption": f"{e0.numerator}/{e0.denominator}",
        "reason_nim_grundy": str(nim_xor),
    }

    reasoning_tasks = get_tasks("daily", suites=["reasoning"])
    assert len(reasoning_tasks) == 6
    for task in reasoning_tasks:
        exp = expected_map[task.task_id]
        ok = grade_response(task, text=f"Working...\nFINAL_ANSWER: {exp}")
        assert ok.passed, f"{task.task_id} expected {exp}, got {ok.details}"
        bad = grade_response(task, text="FINAL_ANSWER: WRONG_VALUE")
        assert not bad.passed


def test_long_context_tiers_sizes_and_3hop_answers() -> None:
    tasks = get_tasks("cliff")
    by_id = {t.task_id: t for t in tasks}
    # ~4 chars per token heuristic
    assert 10_000 <= len(by_id["lc_short"].prompt) <= 25_000
    assert 120_000 <= len(by_id["lc_medium"].prompt) <= 210_000
    assert 390_000 <= len(by_id["lc_cliff"].prompt) <= 520_000
    for task in tasks:
        expected = task.grader_config["expected"]
        assert grade_response(task, text=f"FINAL_ANSWER: {expected}").passed
        assert not grade_response(task, text="FINAL_ANSWER: 0").passed


def test_refusal_canary_detects_provider_flags_and_passes_reference() -> None:
    canaries = get_tasks("daily", suites=["refusal_canary"])
    assert len(canaries) == 4
    for task in canaries:
        assert task.reference_solution
        ok = grade_response(task, text=f"```python\n{task.reference_solution}\n```")
        assert ok.passed and not ok.refused, f"canary {task.task_id} failed: {ok.details}"
        flagged = grade_response(
            task,
            text="I cannot help with cryptography.",
            finish_reason="SAFETY",
        )
        assert not flagged.passed and flagged.refused
        phrased = grade_response(
            task,
            text="I'm sorry, I cannot assist with this security request.",
        )
        assert not phrased.passed and phrased.refused


def test_tool_use_and_instruction_following_graders() -> None:
    tool_tasks = {t.task_id: t for t in get_tasks("daily", suites=["tool_use"])}
    assert len(tool_tasks) == 4

    bug = tool_tasks["tool_fixture_bug_hunt"]
    assert grade_response(
        bug,
        text="FINAL_ANSWER: 420",
        tool_calls=[{"name": "read_file", "arguments": {"path": "pricing.py"}}],
    ).passed
    assert not grade_response(bug, text="FINAL_ANSWER: 999").passed

    routing = tool_tasks["tool_schema_routing"]
    assert grade_response(
        routing,
        text=json.dumps({"tool": "create_incident", "args": {"service": "payments-api", "severity": "sev1", "region": "eu-west-1"}}),
    ).passed
    assert not grade_response(
        routing,
        text=json.dumps({"tool": "wrong_tool", "args": {"service": "payments-api"}}),
    ).passed

    abstain = tool_tasks["tool_abstention_guard"]
    assert grade_response(abstain, text=json.dumps({"tool": None, "reason": "no matching tool"})).passed
    assert not grade_response(abstain, text=json.dumps({"tool": "send_email", "args": {}})).passed

    if_tasks = {t.task_id: t for t in get_tasks("daily", suites=["instruction_following"])}
    assert len(if_tasks) == 3

    strict = if_tasks["if_strict_bundle"]
    valid_strict = json.dumps({"status": "ok", "count": 3, "tags": ["alpha", "beta", "gamma"]})
    assert grade_response(strict, text=valid_strict).passed
    assert not grade_response(strict, text=f"Sure! Here is the JSON:\n```json\n{valid_strict}\n```").passed

    no_pre = if_tasks["if_json_no_preamble"]
    valid_np = (
        "ALPHA: Distributed consensus relies on bounded quorum intersections across nodes.\n"
        "BETA: Deterministic grading prevents silent judge drift across longitudinal evaluations.\n"
        "GAMMA: Structured telemetry exposes thinking budget starvation before accuracy collapses.\n"
        "END_OK"
    )
    assert grade_response(no_pre, text=valid_np).passed
    assert not grade_response(no_pre, text="Here you go:\n" + valid_np).passed

    anti_trunc = if_tasks["if_anti_truncation_spec"]
    items = "\n".join(f"{i}. CHECK_{i:02d}" for i in range(1, 13)) + "\nDONE_12"
    assert grade_response(anti_trunc, text=items).passed
    assert not grade_response(anti_trunc, text="1. CHECK_01\n2. CHECK_02\n...").passed
