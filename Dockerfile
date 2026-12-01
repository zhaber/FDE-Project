# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Stage 1: Builder - install application and GCP runtime extras into an isolated venv
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY voyager_concierge ./voyager_concierge

RUN pip install --no-cache-dir ".[gcp]"

# -----------------------------------------------------------------------------
# Stage 2: Minimal non-root runtime image
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8080 \
    ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false

RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser voyager_concierge ./voyager_concierge

RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["/bin/sh", "-c", "exec adk api_server --host 0.0.0.0 --port ${PORT:-8080} --no-reload --otel_to_cloud ."]
