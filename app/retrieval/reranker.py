"""Cross-encoder reranking (the precision stage).

A bi-encoder (the Phase 3 embedder) encodes query and document *separately* — fast
and great for recall, but it never lets the two texts interact. A cross-encoder
feeds the (query, chunk) pair through the model *together*, so attention can weigh
the query against the document directly. That's far more precise but far more
expensive, so we only ever run it on the small fused candidate pool, never the
whole corpus (DECISIONS D6 / D14).

The model (BAAI/bge-reranker-base) is loaded once as a module-level singleton.
CPU/MPS only — no CUDA, consistent with the embedder.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import settings
from app.retrieval.embedder import _select_device
from app.schemas import RetrievedChunk


@lru_cache(maxsize=1)
def _get_model() -> CrossEncoder:
    """Load (and cache) the cross-encoder on the chosen device."""
    return CrossEncoder(settings.reranker_model, device=_select_device())


def rerank(query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Score each (query, chunk.text) pair and return chunks sorted by score desc.

    Sets `rerank_score` on every chunk and overwrites `score` with it (the
    rerank score is the final ranking signal); `dense_score` / `sparse_score` are
    left untouched for provenance. Returns a new list; inputs are not mutated.
    """
    if not chunks:
        return []

    model = _get_model()
    pairs = [(query, c.text) for c in chunks]
    scores = model.predict(pairs)

    reranked = [
        chunk.model_copy(update={"rerank_score": float(score), "score": float(score)})
        for chunk, score in zip(chunks, scores)
    ]
    reranked.sort(key=lambda c: c.rerank_score, reverse=True)
    return reranked
