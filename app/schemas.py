from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A unit of retrievable text plus where it came from."""

    chunk_id: str = Field(..., description="Stable unique id, e.g. '<doc>::<ordinal>'")
    doc_id: str = Field(..., description="Source filename without extension")
    text: str
    ordinal: int = Field(..., description="Position of this chunk within its document")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class RetrievedChunk(BaseModel):
    """A chunk returned for a query, with scoring provenance."""

    chunk_id: str
    doc_id: str
    text: str
    score: float = Field(..., description="Final ranking score (semantics depend on pipeline stage)")
    # Populated as later stages come online; None when a stage didn't run.
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


class QueryResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    latency_ms: float
    # Per-stage wall-clock in ms (embed, dense_search, sparse_search, fusion,
    # rerank). None when not measured (e.g. served from cache).
    stage_timings: dict[str, float] | None = None
    cached: bool = False


class HealthResponse(BaseModel):
    status: str
    app: str
    index_ready: bool


class UploadResponse(BaseModel):
    """Result of adding a document to the corpus (POST /documents)."""

    doc_id: str
    filename: str
    chunks_indexed: int = Field(..., description="Chunks written for this document")
    total_docs: int = Field(..., description="Documents in the corpus after this upload")
    total_chunks: int = Field(..., description="Chunks in the index after this upload")