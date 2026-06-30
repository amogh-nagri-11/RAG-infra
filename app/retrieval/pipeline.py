"""Retrieval orchestration: dense + sparse -> RRF fusion -> (rerank) -> top-k.

This is the seam the API talks to. The pattern is retrieve-wide-rerank-narrow:
run each retriever over `candidate_pool` candidates, fuse their *rankings* with
RRF, then (when enabled) rerank that small pool with a cross-encoder and keep the
top-k. Each `RetrievedChunk` carries dense / sparse / rerank sub-scores for
provenance (DECISIONS D8); `score` is the final ranking signal — the rerank score
when reranking ran, otherwise the RRF score.

Run as a module for a dense / sparse / fused / reranked comparison:

    python -m app.retrieval.pipeline "your query here"
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.retrieval import dense_index, reranker, sparse_index
from app.retrieval.embedder import embed_texts
from app.retrieval.fusion import reciprocal_rank_fusion
from app.schemas import Chunk, RetrievedChunk

_CHUNKS_FILENAME = "chunks.jsonl"


@lru_cache(maxsize=1)
def _load_chunk_map() -> dict[str, Chunk]:
    """chunk_id -> Chunk, for hydrating fused hits into full text."""
    path: Path = settings.index_dir / _CHUNKS_FILENAME
    with path.open("r", encoding="utf-8") as f:
        chunks = (Chunk.model_validate_json(line) for line in f if line.strip())
        return {c.chunk_id: c for c in chunks}


@contextmanager
def _timed(timings: dict[str, float], key: str):
    """Record the wall-clock duration of a block into `timings[key]` (ms)."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[key] = (time.perf_counter() - start) * 1000


def _hydrate(
    fused: list[tuple[str, float]],
    dense_scores: dict[str, float],
    sparse_scores: dict[str, float],
) -> list[RetrievedChunk]:
    """Turn fused (chunk_id, rrf_score) pairs into RetrievedChunks with provenance."""
    chunk_map = _load_chunk_map()
    candidates: list[RetrievedChunk] = []
    for chunk_id, rrf_score in fused:
        chunk = chunk_map[chunk_id]
        candidates.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=rrf_score,
                dense_score=dense_scores.get(chunk_id),
                sparse_score=sparse_scores.get(chunk_id),
            )
        )
    return candidates


def retrieve(query: str, top_k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
    """Hybrid retrieval with per-stage timings (ms).

    Embeds the query once, runs dense + sparse over the candidate pool, fuses with
    RRF, optionally reranks the pool with the cross-encoder, returns top-k. Returns
    (results, stage_timings). With `rerank_enabled`, top-k is by rerank_score;
    otherwise by RRF score.
    """
    pool = settings.candidate_pool
    timings: dict[str, float] = {}

    with _timed(timings, "embed"):
        query_vec = embed_texts([query])
    with _timed(timings, "dense_search"):
        dense_hits = dense_index.search_vector(query_vec, pool)
    with _timed(timings, "sparse_search"):
        sparse_hits = sparse_index.search(query, pool)
    with _timed(timings, "fusion"):
        fused = reciprocal_rank_fusion([dense_hits, sparse_hits])[:pool]

    candidates = _hydrate(fused, dict(dense_hits), dict(sparse_hits))

    if settings.rerank_enabled:
        with _timed(timings, "rerank"):
            candidates = reranker.rerank(query, candidates)

    return candidates[:top_k], timings


def _format(chunks: list[RetrievedChunk], k: int, score_attr: str) -> list[str]:
    out = []
    for c in chunks[:k]:
        value = getattr(c, score_attr)
        out.append(f"{c.chunk_id:<18} {value:8.4f}" if value is not None else f"{c.chunk_id:<18}    --  ")
    return out


def main() -> None:
    # Default query where lexical and semantic deliberately disagree:
    # "reliable ordered delivery" are verbatim TCP terms (sparse -> tcp_protocol),
    # but the word "espresso" pulls the embedding toward the coffee doc
    # (dense -> espresso). Fusion reconciles; the cross-encoder then judges which
    # candidate actually answers the query by reading query+chunk together.
    query = " ".join(sys.argv[1:]) or "reliable ordered delivery of espresso"
    k = settings.default_top_k

    dense_hits = dense_index.search(query, settings.candidate_pool)
    sparse_hits = sparse_index.search(query, settings.candidate_pool)
    fused = reciprocal_rank_fusion([dense_hits, sparse_hits])
    candidates = _hydrate(fused[:settings.candidate_pool], dict(dense_hits), dict(sparse_hits))
    reranked = reranker.rerank(query, candidates)

    dense_col = [f"{cid:<18} {s:8.4f}" for cid, s in dense_hits[:k]]
    sparse_col = [f"{cid:<18} {s:8.4f}" for cid, s in sparse_hits[:k]]
    fused_col = [f"{cid:<18} {s:8.4f}" for cid, s in fused[:k]]
    rerank_col = _format(reranked, k, "rerank_score")

    print(f"Query: {query!r}\n")
    cols = ["DENSE (cosine)", "SPARSE (bm25)", "FUSED (rrf)", "RERANKED (cross-enc)"]
    width = 30
    print("".join(c.ljust(width) for c in cols))
    print("-" * (width * len(cols)))
    for i in range(k):
        row = [
            dense_col[i] if i < len(dense_col) else "",
            sparse_col[i] if i < len(sparse_col) else "",
            fused_col[i] if i < len(fused_col) else "",
            rerank_col[i] if i < len(rerank_col) else "",
        ]
        print("".join(cell.ljust(width) for cell in row))


if __name__ == "__main__":
    main()
