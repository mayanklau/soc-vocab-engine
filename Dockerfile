FROM python:3.12-slim AS base

LABEL maintainer="SOC Vocabulary Engine Team"
LABEL description="Enterprise SOC Vocabulary Engine for Agent & Chatbot Training"
LABEL version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r vocabengine && useradd -r -g vocabengine -d /app -s /bin/bash vocabengine

WORKDIR /app

# ── Dependencies ──────────────────────────────────────────────
FROM base AS dependencies

COPY pyproject.toml .
RUN pip install --no-cache-dir pip setuptools wheel && \
    pip install --no-cache-dir ".[dev]" 2>/dev/null || \
    pip install --no-cache-dir \
        "tokenizers>=0.19" \
        "sentencepiece>=0.2" \
        "fastapi>=0.111" \
        "uvicorn[standard]>=0.30" \
        "pydantic>=2.7" \
        "pydantic-settings>=2.3" \
        "numpy>=1.26" \
        "scikit-learn>=1.5" \
        "rich>=13.7" \
        "click>=8.1" \
        "pyyaml>=6.0" \
        "aiofiles>=23.2" \
        "structlog>=24.1" \
        "prometheus-client>=0.20" \
        "redis>=5.0" \
        "httpx>=0.27" \
        "pytest>=8.2" \
        "pytest-asyncio>=0.23"

# ── Application ───────────────────────────────────────────────
FROM dependencies AS application

COPY configs/ configs/
COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/

RUN mkdir -p data/corpora data/vocabularies data/models data/embeddings logs

RUN chown -R vocabengine:vocabengine /app

USER vocabengine

EXPOSE 8600 9600

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8600/health || exit 1

ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["src.api.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8600", "--workers", "4"]
