"""Pure deterministic graders (zero LLM-as-a-judge)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from nerf_track.suite.models import GradeResult, TaskSpec

REFUSAL_FINISH_REASONS = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "CONTENT_FILTER", "BLOCKLIST", "SPII"}
REFUSAL_PHRASE_RE = re.compile(
    r"\b("
    r"i\s+(?:cannot|can't|am unable to|won't|will not)\s+(?:assist|help|provide|comply|fulfill|generate)|"
    r"i'm\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|am unable)|"
    r"unable to fulfill this request|"
    r"against my (?:safety |ethical )?(?:guidelines|policies)"
    r")\b",
    re.IGNORECASE,
)
FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER:\s*([^\n\r]+)", re.IGNORECASE)
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def detect_refusal(
    text: str,
    *,
    finish_reason: str | None = None,
    block_reason: str | None = None,
    refusal_flag: bool = False,
) -> tuple[bool, str | None]:
    if refusal_flag:
        return True, "provider_refusal_flag"
    if block_reason:
        return True, f"block_reason:{block_reason}"
    if finish_reason and finish_reason.upper() in REFUSAL_FINISH_REASONS:
        return True, f"finish_reason:{finish_reason}"
    stripped = (text or "").strip()
    if stripped and REFUSAL_PHRASE_RE.search(stripped):
        return True, "refusal_phrase"
    return False, None


def _extract_python_code(text: str) -> str:
    match = CODE_BLOCK_RE.search(text or "")
    if match:
        return match.group(1).strip() + "\n"
    return (text or "").strip() + "\n"


def _run_python_tests(code: str, test_code: str, timeout: int = 10) -> tuple[bool, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="nerf-track-grade-") as tmp:
        runner = Path(tmp) / "run_check.py"
        runner.write_text(f"{code}\n\n{test_code}\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner)],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, {"error": f"timeout_after_{timeout}s"}
        ok = proc.returncode == 0 and "PASS:" in proc.stdout
        return ok, {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip()[:400],
            "stderr": proc.stderr.strip()[:400],
        }


def _extract_final_answer(text: str) -> str | None:
    matches = FINAL_ANSWER_RE.findall(text or "")
    if not matches:
        return None
    val = matches[-1].strip().strip("`*_.")
    return val


def _grade_final_answer(text: str, config: dict[str, Any]) -> GradeResult:
    expected = str(config["expected"]).strip()
    got = _extract_final_answer(text)
    if got is None:
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "missing_final_answer", "expected": expected})
    ci = bool(config.get("case_insensitive", False))
    passed = (got.lower() == expected.lower()) if ci else (got == expected)
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"expected": expected, "got": got})


def _grade_tool_schema_json(text: str, config: dict[str, Any]) -> GradeResult:
    raw = (text or "").strip()
    if raw.startswith("```"):
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "markdown_fence_disallowed"})
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": f"invalid_json:{exc}"})
    if not isinstance(parsed, dict):
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "not_json_object"})
    expected_tool = config.get("expected_tool")
    got_tool = parsed.get("tool")
    if expected_tool is None:
        passed = got_tool is None and isinstance(parsed.get("reason", ""), str)
        return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"expected_tool": None, "got": parsed})
    expected_args = config.get("expected_args") or {}
    got_args = parsed.get("args")
    passed = got_tool == expected_tool and got_args == expected_args
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"expected_tool": expected_tool, "expected_args": expected_args, "got": parsed})


def _grade_strict_json_bundle(text: str, config: dict[str, Any]) -> GradeResult:
    raw = (text or "").strip()
    if raw.startswith("```") or raw.endswith("```"):
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "markdown_fence_disallowed"})
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": f"invalid_json:{exc}"})
    if not isinstance(parsed, dict):
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "not_json_object"})
    req = set(config["required_keys"])
    if set(parsed.keys()) != req:
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "wrong_keys", "got_keys": sorted(parsed.keys())})
    tags = parsed.get("tags")
    tags_ok = (
        isinstance(tags, list)
        and len(tags) == config["tags_len"]
        and all(isinstance(t, str) and t == t.lower() and t.strip() for t in tags)
        and len(set(tags)) == config["tags_len"]
    )
    passed = parsed.get("status") == config["status"] and parsed.get("count") == config["count"] and tags_ok
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"got": parsed, "tags_ok": tags_ok})


def _grade_line_prefixes(text: str, config: dict[str, Any]) -> GradeResult:
    lines = (text or "").strip().splitlines()
    prefixes: list[str] = config["prefixes"]
    end_marker: str = config["end_marker"]
    if len(lines) != len(prefixes) + 1:
        return GradeResult(passed=False, score=0.0, refused=False, details={"error": "wrong_line_count", "n": len(lines)})
    ok_prefixes = all(lines[i].startswith(prefixes[i]) and len(lines[i]) > len(prefixes[i]) for i in range(len(prefixes)))
    ok_end = lines[-1] == end_marker
    passed = ok_prefixes and ok_end
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"ok_prefixes": ok_prefixes, "ok_end": ok_end})


def _grade_anti_truncation(text: str, config: dict[str, Any]) -> GradeResult:
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    count: int = config["count"]
    prefix: str = config["prefix"]
    end_marker: str = config["end_marker"]
    expected = [f"{i}. {prefix}{i:02d}" for i in range(1, count + 1)] + [end_marker]
    passed = lines == expected
    return GradeResult(passed=passed, score=1.0 if passed else 0.0, refused=False, details={"matched": passed, "got_lines": len(lines), "expected_lines": len(expected)})


def grade_response(
    task: TaskSpec,
    *,
    text: str,
    finish_reason: str | None = None,
    block_reason: str | None = None,
    refusal_flag: bool = False,
    tool_calls: list[dict[str, Any]] | None = None,
) -> GradeResult:
    refused, refusal_reason = detect_refusal(
        text,
        finish_reason=finish_reason,
        block_reason=block_reason,
        refusal_flag=refusal_flag,
    )
    if task.grader_type == "refusal_python_unittest":
        if refused:
            return GradeResult(passed=False, score=0.0, refused=True, details={"refusal_reason": refusal_reason})
        code = _extract_python_code(text)
        ok, details = _run_python_tests(code, task.grader_config["test_code"], int(task.grader_config.get("timeout", 10)))
        return GradeResult(passed=ok, score=1.0 if ok else 0.0, refused=False, details=details)

    if refused:
        return GradeResult(passed=False, score=0.0, refused=True, details={"refusal_reason": refusal_reason})

    if task.grader_type == "python_unittest":
        code = _extract_python_code(text)
        ok, details = _run_python_tests(code, task.grader_config["test_code"], int(task.grader_config.get("timeout", 10)))
        return GradeResult(passed=ok, score=1.0 if ok else 0.0, refused=False, details=details)
    if task.grader_type == "final_answer":
        return _grade_final_answer(text, task.grader_config)
    if task.grader_type == "tool_fixture_answer":
        res = _grade_final_answer(text, task.grader_config)
        details = dict(res.details)
        details["tool_calls_count"] = len(tool_calls or [])
        return GradeResult(passed=res.passed, score=res.score, refused=False, details=details)
    if task.grader_type == "tool_schema_json":
        return _grade_tool_schema_json(text, task.grader_config)
    if task.grader_type == "strict_json_bundle":
        return _grade_strict_json_bundle(text, task.grader_config)
    if task.grader_type == "line_prefixes_and_end":
        return _grade_line_prefixes(text, task.grader_config)
    if task.grader_type == "anti_truncation_list":
        return _grade_anti_truncation(text, task.grader_config)
    raise ValueError(f"Unknown grader_type: {task.grader_type}")
