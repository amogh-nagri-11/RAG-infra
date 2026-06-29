# rag-infra

A retrieval-as-infrastructure service — the **R** in RAG, built from primitives.

Index a document set once, then answer many queries against it fast.
`POST /query` returns the most relevant source chunks, ranked. It retrieves;
it does **not** generate. No LangChain, no LlamaIndex — every retrieval
decision is hand-built and inspectable.

## Why
Companion to a Distributed LLM Inference Engine (serving layer); this is the
retrieval layer. The goal is a defensible, framework-free retrieval pipeline:
dense + sparse retrieval, fused and reranked.

## Pipeline
    ingest → chunk → dense (FAISS) + sparse (BM25) → fuse (RRF) → rerank → top-k

## Stack
FastAPI · sentence-transformers (bge-small) · FAISS · rank_bm25 ·
cross-encoder reranker · Redis (caching). Runs CPU/MPS on a MacBook Air M4 —
no GPU, no LLM API needed.

## Status
🚧 In progress — see `CLAUDE.md` for phase tracking.

## Run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload

## Docs
- `CLAUDE.md` — architecture & constraints
- `DECISIONS.md` — design rationale 