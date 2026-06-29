import time
from fastapi import FastAPI

from app.config import settings
from app.schemas import HealthResponse, QueryRequest, QueryResponse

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
    """Stub. Real retrieval lands in Phase 3; fusion/rerank in 5/6."""
    start = time.perf_counter()
    results: list = []  # filled in later phases
    latency_ms = (time.perf_counter() - start) * 1000
    return QueryResponse(query=req.query, results=results, latency_ms=latency_ms)