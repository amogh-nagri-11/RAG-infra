"""Embedding model wrapper (the dense-retrieval *model* half).

Wraps sentence-transformers around BAAI/bge-small-en-v1.5. Kept deliberately
separate from `dense_index` (the storage/search half) so later phases — query
embedding, reranking candidate prep — can reuse one warm model without dragging
FAISS along.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


def _select_device() -> str:
    """Pick the best available local device. No CUDA assumptions.

    MacBook Air M4: MPS when available, else CPU. We never reach for CUDA — this
    project is explicitly CPU/MPS-only.
    """
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load (and cache) the embedding model on the chosen device."""
    return SentenceTransformer(settings.embedding_model, device=_select_device())


def embedding_dim() -> int:
    """Output dimensionality of the embedding model (384 for bge-small)."""
    return _get_model().get_sentence_embedding_dimension()


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts into an (n, dim) float32 array, L2-normalized.

    Normalization means inner product == cosine similarity, which is exactly what
    `faiss.IndexFlatIP` ranks on downstream.
    """
    model = _get_model()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(embeddings, dtype=np.float32)
