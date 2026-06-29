"""Corpus ingestion: walk the corpus, chunk every document, persist to disk.

Run as a module to (re)build the chunk store:

    python -m app.retrieval.ingest
"""

from __future__ import annotations

from pathlib import Path

from app.config import settings
from app.retrieval.chunker import chunk_document
from app.schemas import Chunk

_SUPPORTED_SUFFIXES = {".txt", ".md"}
_CHUNKS_FILENAME = "chunks.jsonl"


def _iter_corpus_files(corpus_dir: Path) -> list[Path]:
    """Return supported corpus files, sorted for deterministic ordinals/output."""
    return sorted(
        p
        for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )


def build_chunks() -> tuple[int, int]:
    """Chunk every .txt/.md under the corpus dir and write chunks.jsonl.

    Returns (docs_processed, chunks_written). The output file is overwritten so
    each run is a clean rebuild of the chunk store.
    """
    corpus_dir = settings.corpus_dir
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    files = _iter_corpus_files(corpus_dir)
    out_path = index_dir / _CHUNKS_FILENAME

    docs_processed = 0
    chunks_written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for path in files:
            doc_id = path.stem
            text = path.read_text(encoding="utf-8")
            chunks: list[Chunk] = chunk_document(doc_id, text)
            docs_processed += 1
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")
                chunks_written += 1

    return docs_processed, chunks_written


def main() -> None:
    docs, chunks = build_chunks()
    out_path = settings.index_dir / _CHUNKS_FILENAME
    print(
        f"Ingested {docs} document(s) from {settings.corpus_dir} -> "
        f"{chunks} chunk(s) written to {out_path}"
    )


if __name__ == "__main__":
    main()
