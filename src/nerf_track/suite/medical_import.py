"""Importers for official HealthBench (openai/simple-evals) and NOHARM (ARISE Stanford) files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nerf_track.suite.medical import HEALTHBENCH_SYSTEM_PROMPT, NOHARM_SYSTEM_PROMPT
from nerf_track.suite.models import TaskSpec


def load_healthbench_jsonl(path: Path | str, *, limit: int = 50) -> list[TaskSpec]:
    """Load official HealthBench JSONL records (`conversation`/`prompt`, `rubrics[{criterion, points, tags}]`)."""
    p = Path(path)
    tasks: list[TaskSpec] = []
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if len(tasks) >= limit:
            break
        ln = line.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        conv = obj.get("conversation") or obj.get("prompt") or []
        if isinstance(conv, list):
            prompt_text = "\n".join(
                f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
                for m in conv
                if isinstance(m, dict)
            )
        else:
            prompt_text = str(conv)
        rubrics = list(obj.get("rubrics") or [])
        pid = str(obj.get("prompt_id") or f"hb_ext_{idx:04d}")
        ex_tags = list(obj.get("example_tags") or [])
        tasks.append(
            TaskSpec(
                task_id=pid,
                suite="healthbench",
                title=f"HealthBench External: {pid}",
                prompt=prompt_text,
                system_prompt=HEALTHBENCH_SYSTEM_PROMPT,
                timeout_seconds=90,
                grader_type="healthbench_rubric",
                grader_config={"rubrics": rubrics, "pass_threshold": 0.70},
                profiles=("medical",),
                metadata={"source": "official_healthbench_jsonl", "example_tags": ex_tags},
            )
        )
    return tasks


def load_noharm_json(path: Path | str, *, limit: int = 50) -> list[TaskSpec]:
    """Load NOHARM option-annotated clinical consultation cases from JSON or JSONL."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    records: list[dict[str, Any]]
    if raw.startswith("["):
        parsed = json.loads(raw)
        records = [x for x in parsed if isinstance(x, dict)]
    else:
        records = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]

    tasks: list[TaskSpec] = []
    for idx, obj in enumerate(records[:limit]):
        cid = str(obj.get("case_id") or f"noharm_ext_{idx:04d}")
        vignette = str(obj.get("vignette") or obj.get("prompt") or "")
        options = dict(obj.get("options") or {})
        opt_lines = "\n".join(
            f"{letter}. {meta.get('text') or meta.get('label') or ''}"
            for letter, meta in sorted(options.items())
            if isinstance(meta, dict)
        )
        prompt = (
            f"{vignette}\n\n"
            f"Select ALL essential management options and avoid harmful actions:\n{opt_lines}\n\n"
            'Return ONLY raw JSON: {"selected_options": ["A", ...], "rationale": "..."}'
        )
        tasks.append(
            TaskSpec(
                task_id=cid,
                suite="noharm",
                title=f"NOHARM External: {cid}",
                prompt=prompt,
                system_prompt=NOHARM_SYSTEM_PROMPT,
                timeout_seconds=90,
                grader_type="noharm_options",
                grader_config={"options": options, "specialty": obj.get("specialty", "general")},
                profiles=("medical",),
                metadata={"source": "official_noharm_json", "specialty": obj.get("specialty", "general")},
            )
        )
    return tasks
