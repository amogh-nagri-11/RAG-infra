"""Retrieval orchestration: dense + sparse -> RRF fusion -> top-k.

This is the seam the API talks to. It runs each retriever wide (over
`candidate_pool` candidates), fuses their *rankings* with RRF, then hydrates the
top-k fused ids into full `RetrievedChunk`s — carrying each chunk's dense and
sparse sub-scores for provenance (DECISIONS D8), with `score` = the RRF score.

Adding a stage later (e.g. Phase 6 reranking on the fused candidate pool) slots
in here without touching the retrievers or the fusion math.

Run as a module for a side-by-side dense / sparse / fused comparison:

    python -m app.retrieval.pipeline "your query here"
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.retrieval import dense_index, sparse_index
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


def retrieve(query: str, top_k: int) -> list[RetrievedChunk]:
    """Hybrid retrieval: fuse dense + sparse over the candidate pool, return top-k."""
    pool = settings.candidate_pool
    dense_hits = dense_index.search(query, pool)
    sparse_hits = sparse_index.search(query, pool)

    fused = reciprocal_rank_fusion([dense_hits, sparse_hits])

    # Look up raw sub-scores by id for provenance on the surviving chunks.
    dense_scores = dict(dense_hits)
    sparse_scores = dict(sparse_hits)
    chunk_map = _load_chunk_map()

    results: list[RetrievedChunk] = []
    for chunk_id, rrf_score in fused[:top_k]:
        chunk = chunk_map[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=rrf_score,
                dense_score=dense_scores.get(chunk_id),
                sparse_score=sparse_scores.get(chunk_id),
            )
        )
    return results


def _format(ranked: list[tuple[str, float]], k: int) -> list[str]:
    return [f"{cid:<18} {score:7.4f}" for cid, score in ranked[:k]]


def main() -> None:
    # Default query where lexical and semantic deliberately disagree:
    # "reliable ordered delivery" are verbatim TCP terms (sparse -> tcp_protocol),
    # but the word "espresso" pulls the embedding toward the coffee doc
    # (dense -> espresso). RRF reconciles the two ranked lists.
    query = " ".join(sys.argv[1:]) or "reliable ordered delivery of espresso"
    k = settings.default_top_k

    dense_hits = dense_index.search(query, settings.candidate_pool)
    sparse_hits = sparse_index.search(query, settings.candidate_pool)
    fused = reciprocal_rank_fusion([dense_hits, sparse_hits])

    dense_col = _format(dense_hits, k)
    sparse_col = _format(sparse_hits, k)
    fused_col = _format(fused, k)

    print(f"Query: {query!r}\n")
    header = f"{'DENSE (cosine)':<28}{'SPARSE (bm25)':<28}{'FUSED (rrf)':<28}"
    print(header)
    print("-" * len(header))
    for i in range(k):
        d = dense_col[i] if i < len(dense_col) else ""
        s = sparse_col[i] if i < len(sparse_col) else ""
        f = fused_col[i] if i < len(fused_col) else ""
        print(f"{d:<28}{s:<28}{f:<28}")


if __name__ == "__main__":
    main()
