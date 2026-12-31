#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

MODELS="${NERF_TRACK_AGY_MODELS:-gemini-4-neon-high,gemini-4-neon-xhigh,gemini-4-hydrogen-high,gemini-helium-high}"
PROFILE="${NERF_TRACK_AGY_PROFILE:-solo_lean}"

uv run nerf-track run --profile "${PROFILE}" --providers agy --agy-models "${MODELS}"

if [ -n "${NERF_TRACK_REMOTE_URL:-}" ] && [ -n "${NERF_TRACK_INGEST_TOKEN:-}" ]; then
  uv run nerf-track sync --to "${NERF_TRACK_REMOTE_URL}" --token "${NERF_TRACK_INGEST_TOKEN}"
fi
