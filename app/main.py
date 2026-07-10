import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app import cache
from app.config import settings
from app.retrieval import dense_index, ingest, pipeline, sparse_index
from app.schemas import Chunk, HealthResponse, QueryRequest, QueryResponse, UploadResponse

app = FastAPI(title=settings.app_name)


def _index_exists() -> bool:
    """True once an index has been built and persisted (Phase 3+)."""
    faiss_path = settings.index_dir / "faiss.index"
    chunks_path = settings.index_dir / "chunks.jsonl"
    return faiss_path.exists() and chunks_path.exists()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        index_ready=_index_exists(),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """Hybrid retrieval: dense + sparse -> RRF -> cross-encoder rerank -> top-k.

    Results are cached in Redis keyed by (normalized query, top_k, rerank_enabled);
    a hit skips the pipeline entirely. Redis is best-effort — see app/cache.py.
    """
    start = time.perf_counter()
    key = cache.make_key(req.query, req.top_k, settings.rerank_enabled)

    cached = cache.get(key)
    if cached is not None:
        latency_ms = (time.perf_counter() - start) * 1000
        return QueryResponse(
            query=req.query,
            results=cached,
            latency_ms=latency_ms,
            stage_timings=None,
            cached=True,
        )

    results, stage_timings = pipeline.retrieve(req.query, req.top_k)
    cache.set(key, results)
    latency_ms = (time.perf_counter() - start) * 1000
    return QueryResponse(
        query=req.query,
        results=results,
        latency_ms=latency_ms,
        stage_timings=stage_timings,
        cached=False,
    )


@app.post("/documents", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Add a document to the corpus and rebuild the index.

    Writes the upload to `corpus_dir`, then re-chunks the whole corpus and
    rebuilds the dense (FAISS) and sparse (BM25) indexes — a full rebuild, not
    an incremental update, consistent with how `ingest`/`dense_index` already
    work at this corpus scale (DECISIONS: simple defaults over premature
    optimization). Also drops the query cache so no stale pre-upload answers
    are served. Synchronous: the request blocks until re-indexing completes.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ingest.SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(ingest.SUPPORTED_SUFFIXES))
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    doc_id = Path(file.filename).stem
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    (settings.corpus_dir / file.filename).write_bytes(contents)

    total_docs, total_chunks = ingest.build_chunks()
    dense_index.build_index()
    sparse_index._load.cache_clear()
    pipeline._load_chunk_map.cache_clear()
    cache.flush()

    chunks_path = settings.index_dir / "chunks.jsonl"
    with chunks_path.open("r", encoding="utf-8") as f:
        chunks_indexed = sum(
            1 for line in f if line.strip() and Chunk.model_validate_json(line).doc_id == doc_id
        )

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunks_indexed=chunks_indexed,
        total_docs=total_docs,
        total_chunks=total_chunks,
    )
