"""Corpus ingestion: walk the corpus, chunk every document, persist to disk.

Run as a module to (re)build the chunk store:

    python -m app.retrieval.ingest
"""

from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader

from app.config import settings
from app.retrieval.chunker import chunk_document, normalize
from app.schemas import Chunk

logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}
_CHUNKS_FILENAME = "chunks.jsonl"

# A PDF that normalizes to fewer than this many characters almost certainly has
# no usable text layer (scanned image, OCR needed) — skip it rather than emit
# garbage chunks. See DECISIONS D2.
_MIN_PDF_TEXT_CHARS = 32


def _iter_corpus_files(corpus_dir: Path) -> list[Path]:
    """Return supported corpus files, sorted for deterministic ordinals/output."""
    return sorted(
        p
        for p in corpus_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )


def _extract_pdf_text(path: Path) -> str:
    """Concatenate the extractable text layer of every page, in page order.

    Text-extraction only: no OCR, no table reconstruction, no multi-column layout
    handling (DECISIONS D2). Pages with no text layer simply contribute nothing.
    """
    reader = PdfReader(str(path))
    pages = (page.extract_text() or "" for page in reader.pages)
    return "\n".join(pages)


def _read_document(path: Path) -> str | None:
    """Return the raw text of a corpus file, or None if it should be skipped.

    `.pdf` goes through pypdf text extraction; everything else is read as plain
    text (`.md` included — no markdown parsing). A PDF whose extracted text is
    below the scanned-document threshold is logged and skipped.
    """
    if path.suffix.lower() == ".pdf":
        text = _extract_pdf_text(path)
        if len(normalize(text)) < _MIN_PDF_TEXT_CHARS:
            logger.warning(
                "Skipping %s: little or no extractable text (likely scanned; "
                "OCR is out of scope).",
                path,
            )
            return None
        return text
    return path.read_text(encoding="utf-8")


def build_chunks() -> tuple[int, int]:
    """Chunk every .txt/.md/.pdf under the corpus dir and write chunks.jsonl.

    Returns (docs_processed, chunks_written); skipped documents (e.g. scanned
    PDFs) are not counted as processed. The output file is overwritten so each
    run is a clean rebuild of the chunk store.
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
            text = _read_document(path)
            if text is None:
                continue
            doc_id = path.stem
            chunks: list[Chunk] = chunk_document(doc_id, text)
            docs_processed += 1
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")
                chunks_written += 1

    return docs_processed, chunks_written


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    docs, chunks = build_chunks()
    out_path = settings.index_dir / _CHUNKS_FILENAME
    print(
        f"Ingested {docs} document(s) from {settings.corpus_dir} -> "
        f"{chunks} chunk(s) written to {out_path}"
    )


if __name__ == "__main__":
    main()
