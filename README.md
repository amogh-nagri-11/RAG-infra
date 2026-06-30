# rag-infra

A retrieval-as-infrastructure service — the **R** in RAG, built from primitives.

Index a `.txt` / `.md` / `.pdf` corpus once, then answer many queries against it
fast. `POST /query` returns the most relevant source chunks, ranked, each with
per-stage score provenance. It **retrieves; it does not generate.** No LangChain,
no LlamaIndex — every retrieval decision is hand-built and inspectable.

Companion to a separate Distributed LLM Inference Engine (the serving layer);
this is the retrieval layer. Runs fully local on CPU/MPS (MacBook Air M4, 16GB) —
no GPU, no LLM API required.

## Pipeline

```
ingest → chunk → dense (FAISS) ┐
                               ├─ fuse (RRF) → rerank (cross-encoder) → top-k
                 sparse (BM25)  ┘
```

- **Chunk** — token-aware sliding window (512 tokens, 64 overlap) using the
  embedding model's own tokenizer, so chunk sizes match what the embedder sees.
- **Dense** — `bge-small-en-v1.5` embeddings, L2-normalized, in a FAISS
  `IndexFlatIP` (inner product == cosine). Captures *meaning*.
- **Sparse** — BM25 over a simple, reproducible tokenizer. Captures *exact terms*.
- **Fuse** — Reciprocal Rank Fusion combines the two rankings by rank, not raw
  score: no normalization, no per-corpus tuning.
- **Rerank** — `bge-reranker-base` cross-encoder rescores the fused candidate
  pool, reading (query, chunk) together for precision. Toggleable.
- **Cache** — Redis caches `query → results`; best-effort, degrades to uncached
  if Redis is down.

See [`DECISIONS.md`](DECISIONS.md) for the rationale behind each choice and
[`CLAUDE.md`](CLAUDE.md) for architecture and constraints.

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Build the index from data/corpus/ (one-time; downloads the embedding model)
python -m app.retrieval.ingest        # corpus  -> data/index/chunks.jsonl
python -m app.retrieval.dense_index   # chunks  -> data/index/faiss.index

# Serve
uvicorn app.main:app --reload
```

> **First run downloads models** (`bge-small-en-v1.5` ~130MB, `bge-reranker-base`
> ~1.1GB) from HuggingFace into your local cache. The first `/query` is slow while
> the reranker loads; subsequent queries are warm (~200ms). Redis is optional —
> without it the service simply runs uncached.

### Query

```bash
curl -s -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query": "connectionless protocol with no delivery guarantee", "top_k": 3}'
```

```jsonc
{
  "query": "connectionless protocol with no delivery guarantee",
  "results": [
    {
      "chunk_id": "udp_protocol::0",
      "doc_id": "udp_protocol",
      "text": "UDP is a connectionless transport protocol ...",
      "score": 0.91,            // final = rerank score
      "dense_score": 0.55,      // provenance: each stage's contribution
      "sparse_score": 6.20,
      "rerank_score": 0.91
    }
  ],
  "latency_ms": 198.7,
  "stage_timings": { "embed": 27.0, "dense_search": 0.04,
                     "sparse_search": 0.05, "fusion": 0.0, "rerank": 171.5 },
  "cached": false
}
```

`GET /health` reports `index_ready`. Interactive docs at `/docs` (Swagger UI).

## Run with Docker

Brings up the API **and** Redis together:

```bash
docker compose up --build
```

The container builds the index on first boot, then serves on
`localhost:8000`. Model and index data persist in named volumes, so only the
first boot pays the download/build cost. `docker compose down -v` clears them.

## Evaluation

A small labeled query set (semantic / lexical / adversarial) scores each stage
with **recall@k** and **MRR**, so every stage earns its place:

```bash
python -m app.eval.run
```

Results on the 18-document sample corpus (20 queries):

| method        | recall@1 | recall@3 |   MRR |
|---------------|:--------:|:--------:|:-----:|
| dense-only    |  0.900   |  0.950   | 0.929 |
| sparse-only   |  0.850   |  0.950   | 0.906 |
| fused (RRF)   |  0.900   |  0.950   | 0.925 |
| **fused+rerank** | **0.900** | **1.000** | **0.942** |

Per-kind, the *why* is clear: on **lexical** queries every method is perfect;
on **semantic** queries sparse-only alone drops (BM25 can't follow a paraphrase),
covered by fusion; on **adversarial** queries (confusable within a topic, e.g.
TCP vs UDP, black holes vs neutron stars) only **fused+rerank** reaches
recall@3 = 1.000 and the top MRR. Fusion buys robustness; reranking buys final
precision.

## Architecture

| Path | Role |
|------|------|
| `app/config.py` | All tunable knobs (chunking, models, top_k, RRF, cache) — single source. |
| `app/schemas.py` | Public contracts. `RetrievedChunk` carries per-stage scores. |
| `app/main.py` | FastAPI routes: `/health`, `/query`. |
| `app/cache.py` | Best-effort Redis query cache with graceful degradation. |
| `app/retrieval/chunker.py` | Token-aware sliding-window chunking. |
| `app/retrieval/ingest.py` | Walk corpus → chunks.jsonl (`.txt`/`.md`/`.pdf`). |
| `app/retrieval/embedder.py` | bge embedding model wrapper (MPS/CPU). |
| `app/retrieval/dense_index.py` | FAISS flat-IP build + search. |
| `app/retrieval/sparse_index.py` | BM25 build + search. |
| `app/retrieval/fusion.py` | Reciprocal Rank Fusion. |
| `app/retrieval/reranker.py` | Cross-encoder rerank stage. |
| `app/retrieval/pipeline.py` | Orchestration + per-stage timing. |
| `app/eval/` | Labeled query set + recall@k / MRR harness. |

## Constraints (by design)

- **No RAG frameworks** — every step hand-built and explainable.
- **Retrieval only** — generation is out of scope.
- **Local, CPU/MPS** — small models (bge-small, bge-reranker-base), no CUDA.
- **`.txt` / `.md` / `.pdf`** — PDF is text-extraction only (no OCR/tables/layout).
