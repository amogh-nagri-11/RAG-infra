# CLAUDE.md — rag-infra

## What this is
A retrieval-as-infrastructure service: the **R** in RAG, built from primitives.
Index a `.txt`/`.md` corpus once, then serve many ranked-chunk queries fast.
It **retrieves, it does not generate** — LLM generation is out of scope (an
optional Groq demo wrapper is the only exception ever permitted).

This is the retrieval-layer companion to a separate Distributed LLM Inference
Engine (the serving layer). Portfolio project for an AI-infra / backend role.

## Hard constraints — do not violate
- **No RAG frameworks.** No LangChain, no LlamaIndex, no Haystack. Every
  retrieval step is hand-built so it's defensible in an interview. If a task
  seems to call for one, stop and ask.
- **Runs on a MacBook Air M4, 16GB, CPU/MPS only.** No CUDA, no GPU assumptions.
  Models must be small and local (bge-small embeddings, bge-reranker-base).
- **No LLM API required to run.** Core path is fully local and offline-capable.
- Document formats: `.txt`, `.md`, and `.pdf` (PDF is text-extraction only —
  no OCR, tables, or multi-column layout handling).
- Index persists to disk (FAISS index + chunks), loaded on startup.

## Architecture (target end state)
Ingest → chunk → {dense (FAISS) + sparse (BM25)} → fuse (RRF) → rerank
(cross-encoder) → top-k. `POST /query` runs this pipeline.

## Key files
- `app/config.py`  — all tunable knobs (chunking, models, top_k). Single source.
- `app/schemas.py` — public contracts. `RetrievedChunk` carries per-stage scores.
- `app/main.py`    — FastAPI routes (`/health`, `/query`).
- `app/retrieval/` — pipeline components (fills up phases 3–6).
- `DECISIONS.md`   — why each choice was made. Read before proposing changes.

## Conventions
- Python 3.11+, type hints everywhere, Pydantic v2.
- Add dependencies only when the phase needs them; pin versions.
- `chunk_id` format: `"<doc_id>::<ordinal>"`. Keep it stable — it's the join key.
- Prefer exact/simple defaults (FAISS flat, RRF no-tuning) over premature optimization.

## Phase status
- [x] Phase 1 — skeleton, contracts, docs
- [x] Phase 2 — ingestion & chunking
- [x] Phase 3 — dense retrieval (FAISS)
- [x] Phase 4 — sparse retrieval (BM25)
- [x] Phase 5 — hybrid fusion (RRF)
- [x] Phase 6 — reranking (cross-encoder)
- [x] Phase 7 — caching, eval, Docker, polish
      (Redis cache, recall@k/MRR eval harness, Dockerfile + compose. The optional
      Groq generation demo was intentionally skipped — service stays retrieval-only.)

## How to run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python -m app.retrieval.ingest        # corpus -> data/index/chunks.jsonl
    python -m app.retrieval.dense_index   # chunks -> data/index/faiss.index
    uvicorn app.main:app --reload
    # GET  http://localhost:8000/health
    # POST http://localhost:8000/query  {"query": "...", "top_k": 5}

    python -m app.eval.run                # recall@k + MRR per stage
    docker compose up --build             # app + Redis together