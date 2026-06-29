"""Sparse lexical retrieval (BM25) over the same chunks as the dense index.

BM25 is the exact-term counterpart to dense retrieval: it rewards literal token
overlap, rare words, and out-of-vocab names that embeddings smooth over. It
returns rankings completely independent of FAISS; Phase 5 fuses the two.

`search` mirrors `dense_index.search` exactly — `list[(chunk_id, score)]`, best
first — so fusion can treat both retrievers uniformly.

Run as a module to eyeball lexical ranking:

    python -m app.retrieval.sparse_index "three-way handshake"
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import settings
from app.schemas import Chunk

_CHUNKS_FILENAME = "chunks.jsonl"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric runs, drop empties.

    Deliberately simple and reproducible: no stemming, no stopword list. The
    same function tokenizes both documents and queries so they share a
    vocabulary. Kept in one place so the lexical contract is defensible.
    """
    return _TOKEN_RE.findall(text.lower())


def _chunks_path() -> Path:
    return settings.index_dir / _CHUNKS_FILENAME


def _read_chunks() -> list[Chunk]:
    path = _chunks_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python -m app.retrieval.ingest` first."
        )
    with path.open("r", encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def build() -> tuple[BM25Okapi, list[str]]:
    """Read chunks.jsonl, tokenize every chunk, build an in-memory BM25 index.

    Returns (bm25, ids) where ids[i] is the chunk_id for document row i. Not
    persisted — see DECISIONS D12 (rebuild-on-startup tradeoff).
    """
    chunks = _read_chunks()
    if not chunks:
        raise ValueError("No chunks to index — chunks.jsonl is empty.")
    corpus = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(corpus)
    ids = [c.chunk_id for c in chunks]
    return bm25, ids


@lru_cache(maxsize=1)
def _load() -> tuple[BM25Okapi, list[str]]:
    """Build once per process and reuse (rebuild is cheap at this scale)."""
    return build()


def search(query: str, k: int) -> list[tuple[str, float]]:
    """Return up to k (chunk_id, bm25_score) pairs, best first."""
    bm25, ids = _load()
    k = min(k, len(ids))
    if k <= 0:
        return []
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(ids, scores), key=lambda pair: pair[1], reverse=True)
    return [(chunk_id, float(score)) for chunk_id, score in ranked[:k]]


def main() -> None:
    query = " ".join(sys.argv[1:]) or "three-way handshake"
    results = search(query, settings.default_top_k)
    print(f"BM25 top {len(results)} for: {query!r}")
    for chunk_id, score in results:
        print(f"  {score:7.3f}  {chunk_id}")


if __name__ == "__main__":
    main()
