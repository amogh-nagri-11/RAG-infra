"""Token-aware sliding-window chunking.

Chunk sizes are measured in *real tokens* produced by the embedding model's
tokenizer (BAAI/bge-small-en-v1.5), so the chunk_size / chunk_overlap knobs in
config map directly to what the embedder will later see — not characters or
whitespace-split words.
"""

from __future__ import annotations

import re
from functools import lru_cache

from tokenizers import Tokenizer

from app.config import settings
from app.schemas import Chunk

_WHITESPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=1)
def _get_tokenizer() -> Tokenizer:
    """Load (and cache) the embedding model's tokenizer.

    Uses the `tokenizers` library directly rather than transformers: bge ships a
    fast `tokenizer.json` on the Hub, so this is the lightest way to get the
    exact tokenization the embedder will use, without pulling in torch.
    """
    return Tokenizer.from_pretrained(settings.embedding_model)


def normalize(text: str) -> str:
    """Strip and collapse runs of whitespace into single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def chunk_document(doc_id: str, text: str) -> list[Chunk]:
    """Split one document into overlapping, token-bounded chunks.

    The document is tokenized once, then a sliding window of `chunk_size` tokens
    advances by `chunk_size - chunk_overlap` each step. Each window is decoded
    back to text, normalized, and emitted as a Chunk with a stable
    `"<doc_id>::<ordinal>"` id (ordinal 0-based per document).
    """
    normalized = normalize(text)
    if not normalized:
        return []

    tokenizer = _get_tokenizer()
    token_ids = tokenizer.encode(normalized, add_special_tokens=False).ids
    if not token_ids:
        return []

    size = settings.chunk_size
    overlap = settings.chunk_overlap
    step = size - overlap
    if step <= 0:
        raise ValueError(
            f"chunk_overlap ({overlap}) must be smaller than chunk_size ({size})"
        )

    chunks: list[Chunk] = []
    ordinal = 0
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + size]
        chunk_text = normalize(tokenizer.decode(window))
        if chunk_text:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::{ordinal}",
                    doc_id=doc_id,
                    text=chunk_text,
                    ordinal=ordinal,
                )
            )
            ordinal += 1
        # Last window reached the end of the document.
        if start + size >= len(token_ids):
            break

    return chunks
