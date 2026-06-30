#!/usr/bin/env bash
# Build the index on first boot, then start the API.
#
# The chunk store + FAISS index aren't baked into the image (they're derived
# artifacts and the corpus may change); we build them into a mounted volume the
# first time the container starts, then reuse them on later starts. Building the
# dense index downloads the embedding model, so the first boot is slow — see the
# README note about model downloads.
set -euo pipefail

if [ ! -f data/index/faiss.index ] || [ ! -f data/index/chunks.jsonl ]; then
    echo "[entrypoint] No index found — building from data/corpus/ ..."
    python -m app.retrieval.ingest
    python -m app.retrieval.dense_index
else
    echo "[entrypoint] Existing index found — skipping build."
fi

echo "[entrypoint] Starting uvicorn on 0.0.0.0:8000 ..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
