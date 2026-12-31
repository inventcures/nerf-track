FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    NERF_TRACK_DATA_DIR=/tmp/nerf-track-data

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY PREREGISTRATION.md GLOSSARY.md SPEC-nerf-track-agy-neon-2026-12-31_1130.md ./

RUN uv pip install --system --no-cache .

RUN mkdir -p /tmp/nerf-track-data

EXPOSE 8000

CMD ["sh", "-c", "uvicorn nerf_track.web.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
