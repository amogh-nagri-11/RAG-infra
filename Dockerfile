# rag-infra — retrieval service image.
# CPU-only (no CUDA): the torch/faiss wheels pulled here are the CPU builds,
# consistent with the project's MacBook/CPU constraint.
FROM python:3.11-slim

# - PYTHONUNBUFFERED: logs stream out immediately (don't sit in a buffer).
# - HF_HOME: where sentence-transformers caches the bge models. Pointed at a
#   directory we mount as a volume in compose so models download once and
#   survive container restarts (see README — first run pulls ~hundreds of MB).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first, in their own layer, so code changes don't re-install them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code, the sample corpus, and the startup script.
COPY app/ ./app/
COPY data/corpus/ ./data/corpus/
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

EXPOSE 8000

# The entrypoint builds the index on first boot (if absent), then serves.
ENTRYPOINT ["./docker-entrypoint.sh"]
