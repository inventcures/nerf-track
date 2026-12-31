#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data

PID_FILE="data/watch.pid"
if [ -f "$PID_FILE" ]; then
  OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "nerf-track watch already running (PID $OLD_PID)."
    exit 0
  fi
fi

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

echo $$ > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

MODELS="${NERF_TRACK_AGY_MODELS:-gemini-4-neon-high,gemini-4-neon-xhigh,gemini-4-hydrogen-high,gemini-helium-high}"
PROFILES="${NERF_TRACK_WATCH_PROFILES:-solo_lean,medical_lean}"
BASE_INTERVAL="${NERF_TRACK_WATCH_BASE_INTERVAL:-90}"
MAX_BACKOFF="${NERF_TRACK_WATCH_MAX_BACKOFF:-1800}"
MIN_QUOTA="${NERF_TRACK_WATCH_MIN_QUOTA:-0.20}"

exec uv run nerf-track watch \
  --base-interval "$BASE_INTERVAL" \
  --max-backoff "$MAX_BACKOFF" \
  --min-quota "$MIN_QUOTA" \
  --models "$MODELS" \
  --profiles "$PROFILES"
