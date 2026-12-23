# syntax=docker/dockerfile:1

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Run as a non-root user.
RUN groupadd --system app \
    && useradd --system --gid app --create-home --home-dir /home/app app

# Install dependencies in a separate layer so code changes rebuild quickly.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app app ./app
COPY --chown=app:app knowledge_base ./knowledge_base
COPY --chown=app:app scripts ./scripts

RUN mkdir -p /app/data/chroma && chown -R app:app /app/data

USER app

EXPOSE 8000

# "Ready" means the API is up AND the vector index is usable.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4).status == 200 else 1)"]

# One worker: the local Chroma index is a single embedded store. Scale by
# moving Chroma to a server before adding workers/replicas.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
