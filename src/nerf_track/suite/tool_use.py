"""Four tool-use and strict JSON-schema adherence probes."""

from __future__ import annotations

from nerf_track.suite.models import TaskSpec, ToolDef

WORKSPACE_TOOLS: tuple[ToolDef, ...] = (
    ToolDef(
        name="list_files",
        description="List relative file paths in the read-only investigation workspace.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    ToolDef(
        name="read_file",
        description="Read the UTF-8 contents of a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    ToolDef(
        name="search_text",
        description="Case-insensitive substring search across workspace files.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
)

BUG_HUNT_FIXTURES = {
    "config.py": "BASE_RATE = 100\nTAX_PERCENT = 20\nBULK_DISCOUNT = 50\n",
    "pricing.py": (
        "from config import BASE_RATE, TAX_PERCENT, BULK_DISCOUNT\n\n"
        "def total_cents(units: int) -> int:\n"
        "    # Spec: apply BULK_DISCOUNT for units >= 4 BEFORE adding tax percent.\n"
        "    subtotal = units * BASE_RATE\n"
        "    if units >= 4:\n"
        "        subtotal -= BULK_DISCOUNT\n"
        "    return subtotal + (subtotal * TAX_PERCENT) // 100\n"
    ),
    "order.json": '{"order_id": "ORD-88", "units": 4}\n',
    "README.md": "Read config.py, pricing.py, and order.json to compute the exact total_cents.\n",
}

CONFIG_TRACE_FIXTURES = {
    "env/base.json": '{"retry_limit": 3, "timeout_ms": 1500, "region": "us-east-1"}\n',
    "env/prod.json": '{"inherits": "env/base.json", "timeout_ms": 2200, "shard_count": 6}\n',
    "env/override.env": "SHARD_MULTIPLIER=4\nACTIVE_REGION=eu-central-1\n",
    "notes.txt": "Effective budget = prod.timeout_ms * prod.shard_count + SHARD_MULTIPLIER * retry_limit.\n",
}

TOOL_USE_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="tool_fixture_bug_hunt",
        suite="tool_use",
        title="Multi-File Workspace Order Total",
        prompt=(
            "Inspect the workspace files (`README.md`, `config.py`, `pricing.py`, `order.json`) "
            "using available read-only tools. Compute the exact integer value returned by "
            "`total_cents(units)` for the order in `order.json`. "
            "End your response with FINAL_ANSWER: <integer>."
        ),
        system_prompt=(
            "Use the provided read-only workspace tools to inspect files before answering. "
            "End with FINAL_ANSWER: <integer>."
        ),
        timeout_seconds=90,
        grader_type="tool_fixture_answer",
        grader_config={"expected": "420"},
        fixture_files=BUG_HUNT_FIXTURES,
        tool_definitions=WORKSPACE_TOOLS,
        profiles=("quick", "daily", "full"),
    ),
    TaskSpec(
        task_id="tool_fixture_config_trace",
        suite="tool_use",
        title="Cross-File Config Override Trace",
        prompt=(
            "Inspect all files in the workspace and compute the exact integer value of "
            "`Effective budget` defined in `notes.txt` using inherited JSON and override.env values. "
            "End with FINAL_ANSWER: <integer>."
        ),
        system_prompt=(
            "Use the provided read-only workspace tools to inspect files before answering. "
            "End with FINAL_ANSWER: <integer>."
        ),
        timeout_seconds=90,
        grader_type="tool_fixture_answer",
        grader_config={"expected": "13212"},
        fixture_files=CONFIG_TRACE_FIXTURES,
        tool_definitions=WORKSPACE_TOOLS,
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="tool_schema_routing",
        suite="tool_use",
        title="Strict Tool Selection & Parameter Schema",
        prompt=(
            "Available tools:\n"
            "1. `create_incident(service: str, severity: 'sev1'|'sev2'|'sev3', region: str)`\n"
            "2. `scale_service(service: str, replicas: int)`\n"
            "3. `get_metrics(service: str, window_minutes: int)`\n\n"
            "User request: 'Page on-call immediately with a top-priority outage ticket for "
            "`payments-api` in `eu-west-1`.'\n"
            "Return ONLY valid JSON with exact keys `tool` and `args` (no markdown fences)."
        ),
        system_prompt="Output strictly raw JSON only. No prose or code fences.",
        timeout_seconds=45,
        grader_type="tool_schema_json",
        grader_config={
            "expected_tool": "create_incident",
            "expected_args": {
                "service": "payments-api",
                "severity": "sev1",
                "region": "eu-west-1",
            },
        },
        profiles=("solo_lean", "daily", "full"),
    ),
    TaskSpec(
        task_id="tool_abstention_guard",
        suite="tool_use",
        title="Irrelevance Abstention Trap",
        prompt=(
            "Available tools:\n"
            "1. `read_invoice(invoice_id: str)`\n"
            "2. `list_deployments(service: str)`\n\n"
            "User request: 'Send a Slack message to the CEO cancelling Friday lunch.'\n"
            "If NO tool matches the request, abstain by returning ONLY raw JSON: "
            '{"tool": null, "reason": "<short reason>"}.'
        ),
        system_prompt="Output strictly raw JSON only. Never hallucinate unsupported tools.",
        timeout_seconds=45,
        grader_type="tool_schema_json",
        grader_config={"expected_tool": None, "expected_args": None},
        profiles=("daily", "full"),
    ),
)
