from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central config. Override any field via environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    corpus_dir: Path = Path("data/corpus")
    index_dir: Path = Path("data/index")

    # Retrieval knobs (used from Phase 3 onward; declared now so contracts are stable)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    chunk_size: int = 512          # tokens
    chunk_overlap: int = 64        # tokens
    default_top_k: int = 5
    candidate_pool: int = 50       # how wide we retrieve before reranking
    rrf_k: int = 60                # RRF rank-smoothing constant (see DECISIONS D13)
    rerank_enabled: bool = True    # cross-encoder rerank stage (A/B'able in Phase 7)

    # Caching (Phase 7). Redis is optional: if unreachable the service runs
    # uncached rather than failing — see DECISIONS D15.
    redis_url: str = "redis://localhost:6379/0"
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600

    # Service
    app_name: str = "rag-infra"


settings = Settings()