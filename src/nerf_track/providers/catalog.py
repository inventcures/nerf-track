"""Multi-family OpenRouter and Antigravity model catalog with reference pricing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    family: str
    display_name: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    cache_read_per_1m_usd: float | None = None
    agy_model_id: str | None = None
    direct_gemini_id: str | None = None
    context_tokens: int | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_OPENROUTER_GEMINI_MODELS: tuple[str, ...] = (
    "google/gemini-4-neon",
    "google/gemini-4-hydrogen",
    "google/gemini-helium",
)

DEFAULT_AGY_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
    "gemini-4-hydrogen-high",
    "gemini-helium-high",
)

MODEL_CATALOG: dict[str, ModelSpec] = {
    # Gemini (primary solo-dev & Gemini Ultra focus)
    "google/gemini-4-neon": ModelSpec(
        slug="google/gemini-4-neon",
        family="gemini",
        display_name="Gemini 4 Neon",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        cache_read_per_1m_usd=0.15,
        agy_model_id="gemini-4-neon-high",
        direct_gemini_id="gemini-4-neon",
        context_tokens=1_050_000,
        notes="Primary coding/STEM target; :batch $1.50/$7.50",
    ),
    "google/gemini-4-hydrogen": ModelSpec(
        slug="google/gemini-4-hydrogen",
        family="gemini",
        display_name="Gemini 4 Hydrogen",
        input_per_1m_usd=1.50,
        output_per_1m_usd=7.50,
        cache_read_per_1m_usd=0.075,
        agy_model_id="gemini-4-hydrogen-high",
        direct_gemini_id="gemini-4-hydrogen",
        context_tokens=1_050_000,
        notes="High-efficiency workhorse; :batch $0.75/$3.75",
    ),
    "google/gemini-helium": ModelSpec(
        slug="google/gemini-helium",
        family="gemini",
        display_name="Gemini Helium",
        input_per_1m_usd=1.50,
        output_per_1m_usd=7.50,
        cache_read_per_1m_usd=0.075,
        agy_model_id="gemini-helium-high",
        direct_gemini_id="gemini-helium",
        context_tokens=1_050_000,
        notes="Successor to Hydrogen; :batch $0.75/$3.75",
    ),
    "google/gemini-4-carbon": ModelSpec(
        slug="google/gemini-4-carbon",
        family="gemini",
        display_name="Gemini 4 Carbon",
        input_per_1m_usd=5.00,
        output_per_1m_usd=25.00,
        agy_model_id="gemini-4-carbon-high",
        direct_gemini_id="gemini-4-carbon",
        context_tokens=1_050_000,
        notes="Deep frontier reasoning reference arm",
    ),
    # Qwen (open-weight MoE / frontier)
    "qwen/qwen4-35b-a3b": ModelSpec(
        slug="qwen/qwen4-35b-a3b",
        family="qwen",
        display_name="Qwen 4 35B-A3B",
        input_per_1m_usd=0.02,
        output_per_1m_usd=0.15,
        notes="Ultra-low-cost open-weight MoE",
    ),
    "qwen/qwen3.6-35b-a3b": ModelSpec(
        slug="qwen/qwen3.6-35b-a3b",
        family="qwen",
        display_name="Qwen 3.6 35B-A3B",
        input_per_1m_usd=0.12,
        output_per_1m_usd=0.90,
        notes="Mid open-weight MoE",
    ),
    "qwen/qwen3.8-2.4t-a95b": ModelSpec(
        slug="qwen/qwen3.8-2.4t-a95b",
        family="qwen",
        display_name="Qwen 3.8 2.4T-A95B",
        input_per_1m_usd=2.00,
        output_per_1m_usd=6.00,
        notes="Frontier open-weight MoE",
    ),
    # Kimi (Moonshot AI)
    "moonshotai/kimi-k3.2-flash": ModelSpec(
        slug="moonshotai/kimi-k3.2-flash",
        family="kimi",
        display_name="Kimi K3.2 Flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=1.20,
        notes="Fast reasoning model",
    ),
    "moonshotai/kimi-k2.5": ModelSpec(
        slug="moonshotai/kimi-k2.5",
        family="kimi",
        display_name="Kimi K2.5",
        input_per_1m_usd=0.50,
        output_per_1m_usd=2.50,
        notes="General reasoning",
    ),
    "moonshotai/kimi-k3.1-pro": ModelSpec(
        slug="moonshotai/kimi-k3.1-pro",
        family="kimi",
        display_name="Kimi K3.1 Pro",
        input_per_1m_usd=0.207,
        output_per_1m_usd=8.10,
        notes="Deep reasoning",
    ),
    # Claude (Anthropic)
    "anthropic/claude-haiku-5.5": ModelSpec(
        slug="anthropic/claude-haiku-5.5",
        family="claude",
        display_name="Claude Haiku 5.5",
        input_per_1m_usd=0.10,
        output_per_1m_usd=0.50,
        notes="Low-cost control arm",
    ),
    "anthropic/claude-sonnet-4.6": ModelSpec(
        slug="anthropic/claude-sonnet-4.6",
        family="claude",
        display_name="Claude Sonnet 4.6",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
        notes="Standard frontier coding",
    ),
    "anthropic/claude-opus-5.5": ModelSpec(
        slug="anthropic/claude-opus-5.5",
        family="claude",
        display_name="Claude Opus 5.5",
        input_per_1m_usd=4.00,
        output_per_1m_usd=20.00,
        agy_model_id="claude-opus-5-5-high",
        notes="Deep frontier reasoning",
    ),
    # ChatGPT / OpenAI
    "openai/gpt-oss-120b": ModelSpec(
        slug="openai/gpt-oss-120b",
        family="chatgpt",
        display_name="GPT-OSS 120B",
        input_per_1m_usd=0.037,
        output_per_1m_usd=0.17,
        notes="Open-weight baseline",
    ),
    "openai/gpt-5.4": ModelSpec(
        slug="openai/gpt-5.4",
        family="chatgpt",
        display_name="GPT-5.4",
        input_per_1m_usd=2.50,
        output_per_1m_usd=15.00,
        notes="Frontier general",
    ),
    "openai/gpt-6.1-sol": ModelSpec(
        slug="openai/gpt-6.1-sol",
        family="chatgpt",
        display_name="GPT-6.1 Sol",
        input_per_1m_usd=2.00,
        output_per_1m_usd=10.00,
        notes="Reasoning flagship",
    ),
    "openai/gpt-6-astra": ModelSpec(
        slug="openai/gpt-6-astra",
        family="chatgpt",
        display_name="GPT-6 Astra",
        input_per_1m_usd=10.00,
        output_per_1m_usd=50.00,
        notes="Ultra-frontier reference",
    ),
}


def infer_family(model_slug: str) -> str:
    low = (model_slug or "").lower()
    if "gemini" in low or "neon" in low or "hydrogen" in low or "helium" in low or "carbon" in low:
        return "gemini"
    if "qwen" in low:
        return "qwen"
    if "kimi" in low or "moonshot" in low:
        return "kimi"
    if "claude" in low or "anthropic" in low:
        return "claude"
    if "gpt" in low or "openai" in low or "o3" in low or "o4" in low:
        return "chatgpt"
    return "other"


def list_catalog_by_family() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for spec in MODEL_CATALOG.values():
        grouped.setdefault(spec.family, []).append(spec.to_dict())
    return grouped


def estimate_probe_cost_usd(
    model_slug: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
    spec = MODEL_CATALOG.get(model_slug)
    if spec is None:
        return 0.0
    uncached_in = max(0, input_tokens - cache_read_tokens)
    cache_rate = spec.cache_read_per_1m_usd if spec.cache_read_per_1m_usd is not None else spec.input_per_1m_usd
    return (
        uncached_in * spec.input_per_1m_usd
        + cache_read_tokens * cache_rate
        + output_tokens * spec.output_per_1m_usd
    ) / 1_000_000.0
