import time

from fastapi import FastAPI

from app import cache
from app.config import settings
from app.retrieval import pipeline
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
