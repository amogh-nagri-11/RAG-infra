# DECISIONS.md

Design rationale. Each entry is a choice + why, so it's defensible later.

## D1 — No RAG framework (LangChain/LlamaIndex)
The project's value is demonstrating that retrieval is understood, not glued
together. Frameworks hide the mechanism (chunking, fusion, reranking) that's
exactly what an interviewer probes. Cost: more code. Benefit: every line is
explainable.

## D2 — `.txt`/`.md` only
PDF parsing introduces extraction noise (layout, tables, OCR) orthogonal to
retrieval quality. Scoping it out keeps focus on the retrieval pipeline.

## D3 — FAISS flat (exact) index, not HNSW/IVF
At portfolio corpus scale (thousands of chunks, not millions), exact search is
fast enough and returns ground-truth nearest neighbours. ANN indexes trade
recall for speed we don't need yet. Defensible default; swap is a config change.

## D4 — bge-small-en-v1.5 embeddings
Strong quality-per-byte on MTEB for its size; runs comfortably on CPU/MPS in
16GB. Small enough to embed a corpus quickly without a GPU.

## D5 — Hybrid (dense + sparse), fused with RRF
Dense captures semantics; sparse (BM25) captures exact terms, rare tokens, and
out-of-vocab names. RRF combines rankings without score normalization or tuning
— robust and parameter-light. This is the project's central signal.

## D6 — Cross-encoder reranking on a candidate pool
Bi-encoders are fast but coarse; cross-encoders are precise but slow. Standard
pattern: retrieve wide (RRF over ~50 candidates), rerank narrow to top-k. Best
of both — recall from retrieval, precision from reranking.

## D7 — Index persisted to disk
Embedding a corpus is the expensive step; doing it per-restart is wasteful and
unlike production. Persist FAISS + chunks, load on startup.

## D8 — Score provenance in the response
`RetrievedChunk` carries dense/sparse/rerank sub-scores alongside the final
score. Makes the pipeline inspectable and the demo legible — you can see *why*
a chunk ranked where it did.