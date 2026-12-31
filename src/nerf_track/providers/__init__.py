"""Unified multi-provider adapters (OpenRouter, Antigravity CLI, Direct Gemini API)."""

from nerf_track.providers.agy import AgyProvider
from nerf_track.providers.base import ProviderAdapter, ProviderResponse, execute_workspace_tool
from nerf_track.providers.catalog import (
    DEFAULT_AGY_GEMINI_MODELS,
    DEFAULT_OPENROUTER_GEMINI_MODELS,
    MODEL_CATALOG,
    ModelSpec,
    estimate_probe_cost_usd,
    list_catalog_by_family,
)
from nerf_track.providers.gemini_api import GeminiApiProvider
from nerf_track.providers.openrouter import OpenRouterProvider

__all__ = [
    "AgyProvider",
    "DEFAULT_AGY_GEMINI_MODELS",
    "DEFAULT_OPENROUTER_GEMINI_MODELS",
    "GeminiApiProvider",
    "MODEL_CATALOG",
    "ModelSpec",
    "OpenRouterProvider",
    "ProviderAdapter",
    "ProviderResponse",
    "estimate_probe_cost_usd",
    "execute_workspace_tool",
    "list_catalog_by_family",
]
