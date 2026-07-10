"""Query-result cache backed by Redis, with graceful degradation.

Caches `query -> results` keyed by (normalized query, top_k, rerank_enabled). A
cache hit skips the entire retrieval pipeline (embed + search + fusion + rerank),
which is where ~all the latency lives.

Redis is treated as a best-effort accelerator, never a hard dependency: if it's
unreachable, every cache operation degrades to a no-op (logged once) and the
service runs uncached rather than erroring. See DECISIONS D15.
"""

from __future__ import annotations

import json
import logging

import redis

from app.config import settings
from app.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

_KEY_PREFIX = "rag:q"
_client: redis.Redis | None = None
_warned = False  # so an unreachable Redis logs once, not per request


def _get_client() -> redis.Redis:
    """Lazily build the Redis client. `from_url` is lazy — no connection yet."""
    global _client
    if _client is None:
        _client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=0.3,
            socket_timeout=0.3,
            decode_responses=True,
        )
    return _client


def _degrade(action: str, exc: Exception) -> None:
    global _warned
    if not _warned:
        logger.warning(
            "Redis unavailable (%s on %s); serving uncached for now.", exc, action
        )
        _warned = True


def make_key(query: str, top_k: int, rerank_enabled: bool) -> str:
    """Stable cache key. Query is normalized (lowercased, whitespace-collapsed)
    so trivially different spellings of the same query share a cache entry."""
    norm = " ".join(query.lower().split())
    return f"{_KEY_PREFIX}:{int(rerank_enabled)}:{top_k}:{norm}"


def get(key: str) -> list[RetrievedChunk] | None:
    """Return cached results for `key`, or None on miss / Redis unavailable."""
    if not settings.cache_enabled:
        return None
    try:
        raw = _get_client().get(key)
    except redis.RedisError as exc:
        _degrade("get", exc)
        return None
    if raw is None:
        return None
    return [RetrievedChunk(**d) for d in json.loads(raw)]


def set(key: str, results: list[RetrievedChunk]) -> None:
    """Store results under `key` with the configured TTL. No-op if unavailable."""
    if not settings.cache_enabled:
        return
    payload = json.dumps([r.model_dump() for r in results])
    try:
        _get_client().set(key, payload, ex=settings.cache_ttl_seconds)
    except redis.RedisError as exc:
        _degrade("set", exc)


def flush() -> None:
    """Drop every cached query result. Call after the corpus changes (e.g. a new
    document is indexed) so stale answers aren't served from before it existed."""
    if not settings.cache_enabled:
        return
    try:
        client = _get_client()
        keys = list(client.scan_iter(match=f"{_KEY_PREFIX}:*"))
        if keys:
            client.delete(*keys)
    except redis.RedisError as exc:
        _degrade("flush", exc)
