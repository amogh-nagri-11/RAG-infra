"""Dense index (the dense-retrieval *storage/search* half).

Builds and queries a `faiss.IndexFlatIP` over L2-normalized chunk embeddings.
Because vectors are normalized (see `embedder.embed_texts`), inner product equals
cosine similarity, so flat IP search returns exact cosine-nearest neighbours.

Kept separate from `embedder` on purpose: this module owns persistence and
search; the embedder owns the model. Run as a module to (re)build the index:

    python -m app.retrieval.dense_index
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import faiss

from app.config import settings
from app.retrieval.embedder import embed_texts
from app.schemas import Chunk

_CHUNKS_FILENAME = "chunks.jsonl"
_INDEX_FILENAME = "faiss.index"
_IDS_FILENAME = "faiss_ids.json"  # chunk_id per row, in index order


def _chunks_path() -> Path:
    return settings.index_dir / _CHUNKS_FILENAME


def _index_path() -> Path:
    return settings.index_dir / _INDEX_FILENAME


def _ids_path() -> Path:
    return settings.index_dir / _IDS_FILENAME


def _read_chunks() -> list[Chunk]:
    path = _chunks_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python -m app.retrieval.ingest` first."
        )
    with path.open("r", encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def build_index() -> int:
    """Embed every chunk and persist a flat-IP FAISS index + id mapping.

    Returns the number of vectors indexed. Row i of the index corresponds to
    `ids[i]` in the persisted id mapping, so search can recover chunk_ids.
    """
    chunks = _read_chunks()
    if not chunks:
        raise ValueError("No chunks to index — chunks.jsonl is empty.")

    embeddings = embed_texts([c.text for c in chunks])
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_index_path()))
    _ids_path().write_text(
        json.dumps([c.chunk_id for c in chunks]), encoding="utf-8"
    )

    # A rebuild invalidates anything cached in-process.
    _load.cache_clear()
    return index.ntotal


@lru_cache(maxsize=1)
def _load() -> tuple[faiss.Index, list[str]]:
    """Load the persisted index + id mapping once, then reuse."""
    index_path, ids_path = _index_path(), _ids_path()
    if not index_path.exists() or not ids_path.exists():
        raise FileNotFoundError(
            f"Dense index not found at {index_path} — run "
            "`python -m app.retrieval.dense_index` first."
        )
    index = faiss.read_index(str(index_path))
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    return index, ids


def search_vector(query_vec, k: int) -> list[tuple[str, float]]:
    """Search the index with an already-embedded (1, dim) query vector.

    Split out from `search` so callers that want to time embedding separately
    (the pipeline's stage instrumentation) can embed once and search here.
    """
    index, ids = _load()
    k = min(k, index.ntotal)
    if k <= 0:
        return []
    scores, rows = index.search(query_vec, k)
    results: list[tuple[str, float]] = []
    for row, score in zip(rows[0], scores[0]):
        if row == -1:  # fewer results than k
            continue
        results.append((ids[row], float(score)))
    return results


def search(query: str, k: int) -> list[tuple[str, float]]:
    """Return up to k (chunk_id, cosine_score) pairs, best first."""
    return search_vector(embed_texts([query]), k)


def main() -> None:
    n = build_index()
    print(f"Built dense index: {n} vector(s) -> {_index_path()}")


if __name__ == "__main__":
    main()
