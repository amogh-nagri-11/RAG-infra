"""Reciprocal Rank Fusion (RRF) — combine many ranked lists into one.

RRF is deliberately *score-agnostic*: it fuses on each item's **rank** within a
retriever's list, never the raw similarity/BM25 scores. A document's fused score
is

    score(d) = sum over retrievers r of  1 / (k_rrf + rank_r(d))

where rank is 1-based within retriever r's result list, and retrievers that
didn't return d simply contribute nothing. This sidesteps the core problem of
mixing a cosine score (~0..1) with a BM25 score (unbounded) — see DECISIONS D13.

The signature takes a *list of ranked lists* so the retriever set is open-ended:
dense + sparse today, +reranker or more tomorrow, with no code change here.
"""

from __future__ import annotations

from app.config import settings


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k_rrf: int | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked `(chunk_id, score)` lists into one, best first.

    Each input list is assumed already sorted best-first; only the *order*
    matters (raw scores are ignored). Returns `(chunk_id, rrf_score)` sorted by
    descending RRF score.
    """
    k = settings.rrf_k if k_rrf is None else k_rrf

    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for position, (chunk_id, _score) in enumerate(ranked):
            rank = position + 1  # 1-based
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)
