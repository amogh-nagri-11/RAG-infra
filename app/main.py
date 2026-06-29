import time

from fastapi import FastAPI

from app.config import settings
from app.retrieval import dense_index
from app.schemas import (
    Chunk,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
)

app = FastAPI(title=settings.app_name)


def _index_exists() -> bool:
    """True once an index has been built and persisted (Phase 3+)."""
    faiss_path = settings.index_dir / "faiss.index"
    chunks_path = settings.index_dir / "chunks.jsonl"
    return faiss_path.exists() and chunks_path.exists()


def _load_chunk_map() -> dict[str, Chunk]:
    """chunk_id -> Chunk, read from chunks.jsonl, for hydrating search hits."""
    chunks_path = settings.index_dir / "chunks.jsonl"
    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = (Chunk.model_validate_json(line) for line in f if line.strip())
        return {c.chunk_id: c for c in chunks}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        index_ready=_index_exists(),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    """Dense retrieval (Phase 3). Sparse/fusion/rerank land in phases 4–6."""
    start = time.perf_counter()

    hits = dense_index.search(req.query, req.top_k)
    chunk_map = _load_chunk_map()

    results: list[RetrievedChunk] = []
    for chunk_id, score in hits:
        chunk = chunk_map[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=score,
                dense_score=score,
            )
        )

    latency_ms = (time.perf_counter() - start) * 1000
    return QueryResponse(query=req.query, results=results, latency_ms=latency_ms)
