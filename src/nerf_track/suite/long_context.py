"""Three deterministic seeded 3-hop long-context probes (4k, 40k, and >100k cliff)."""

from __future__ import annotations

import random

from nerf_track.suite.models import TaskSpec

LONG_CONTEXT_SYSTEM_PROMPT = (
    "Read the entire log corpus carefully and synthesize the 3 matching configuration/incident "
    "records. End with FINAL_ANSWER: <integer>."
)


def _build_corpus(
    *,
    seed: int,
    target_chars: int,
    shard_id: str,
    base_quota: int,
    multiplier: int,
    incident_offset: int,
) -> str:
    rng = random.Random(seed)
    services = ["auth-gw", "ledger-core", "search-idx", "billing-q", "media-edge", "ingest-hub"]
    regions = ["us-east-1", "eu-west-1", "ap-south-1", "us-west-2"]
    lines: list[str] = []
    idx = 0
    total = 0
    # Generate realistic engineering telemetry lines
    while total < target_chars:
        svc = services[idx % len(services)]
        reg = regions[(idx // 3) % len(regions)]
        lat = rng.randint(18, 940)
        qps = rng.randint(40, 2200)
        mem = rng.randint(120, 4096)
        line = (
            f"2026-12-{(idx % 28) + 1:02d}T{idx % 24:02d}:{(idx * 7) % 60:02d}:00Z "
            f"INFO svc={svc} region={reg} req_id=r{idx:06d} latency_ms={lat} qps={qps} "
            f"mem_mb={mem} cache_hit={rng.randint(50, 99)}% status=OK"
        )
        lines.append(line)
        total += len(line) + 1
        idx += 1

    # Inject 3 scattered interdependent records at ~18%, ~53%, and ~84% depth
    n = len(lines)
    p1, p2, p3 = int(n * 0.18), int(n * 0.53), int(n * 0.84)
    lines[p1] = (
        f"2026-12-10T04:12:00Z CONFIG_RECORD shard={shard_id} field=BASE_QUOTA value={base_quota} "
        f"status=AUTHORITATIVE note=use_with_multiplier"
    )
    lines[p2] = (
        f"2026-12-15T11:27:00Z CONFIG_RECORD shard={shard_id} field=QUOTA_MULTIPLIER value={multiplier} "
        f"status=AUTHORITATIVE note=apply_to_base_quota"
    )
    lines[p3] = (
        f"2026-12-20T19:41:00Z INCIDENT_ADJUSTMENT shard={shard_id} field=OFFSET value={incident_offset} "
        f"status=AUTHORITATIVE note=subtract_from_scaled_quota"
    )
    return "\n".join(lines)


def _make_lc_task(
    *,
    task_id: str,
    title: str,
    seed: int,
    target_chars: int,
    shard_id: str,
    base_quota: int,
    multiplier: int,
    incident_offset: int,
    profiles: tuple[str, ...],
    timeout_seconds: int,
) -> TaskSpec:
    corpus = _build_corpus(
        seed=seed,
        target_chars=target_chars,
        shard_id=shard_id,
        base_quota=base_quota,
        multiplier=multiplier,
        incident_offset=incident_offset,
    )
    expected = base_quota * multiplier - incident_offset
    prompt = (
        f"Across the engineering log corpus below, locate the 3 AUTHORITATIVE records for "
        f"`shard={shard_id}`:\n"
        f"1. `BASE_QUOTA`\n2. `QUOTA_MULTIPLIER`\n3. `OFFSET`\n\n"
        f"Compute `FINAL = BASE_QUOTA * QUOTA_MULTIPLIER - OFFSET`.\n"
        f"Output FINAL_ANSWER: <integer>.\n\n"
        f"--- BEGIN LOG CORPUS ---\n{corpus}\n--- END LOG CORPUS ---\n\n"
        f"Reminder: compute BASE_QUOTA * QUOTA_MULTIPLIER - OFFSET for shard={shard_id}. "
        f"End with FINAL_ANSWER: <integer>."
    )
    return TaskSpec(
        task_id=task_id,
        suite="long_context",
        title=title,
        prompt=prompt,
        system_prompt=LONG_CONTEXT_SYSTEM_PROMPT,
        timeout_seconds=timeout_seconds,
        grader_type="final_answer",
        grader_config={"expected": str(expected)},
        profiles=profiles,
        metadata={"approx_tokens": len(prompt) // 4, "shard_id": shard_id},
    )


LONG_CONTEXT_TASKS: tuple[TaskSpec, ...] = (
    _make_lc_task(
        task_id="lc_short",
        title="3-Hop Log Synthesis (~4k tokens)",
        seed=4001,
        target_chars=15_500,
        shard_id="neon-alpha-4k",
        base_quota=317,
        multiplier=14,
        incident_offset=289,
        profiles=("solo_lean", "quick", "daily", "full", "cliff"),
        timeout_seconds=60,
    ),
    _make_lc_task(
        task_id="lc_medium",
        title="3-Hop Log Synthesis (~40k tokens)",
        seed=4002,
        target_chars=160_000,
        shard_id="neon-beta-40k",
        base_quota=423,
        multiplier=19,
        incident_offset=517,
        profiles=("daily", "full", "cliff"),
        timeout_seconds=120,
    ),
    _make_lc_task(
        task_id="lc_cliff",
        title="3-Hop Log Synthesis (>100k Thinking Cliff)",
        seed=4003,
        target_chars=440_000,
        shard_id="neon-cliff-110k",
        base_quota=541,
        multiplier=23,
        incident_offset=638,
        profiles=("daily", "full", "cliff"),
        timeout_seconds=180,
    ),
)
