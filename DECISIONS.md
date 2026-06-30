# DECISIONS.md

Design rationale. Each entry is a choice + why, so it's defensible later.

## D1 — No RAG framework (LangChain/LlamaIndex)
The project's value is demonstrating that retrieval is understood, not glued
together. Frameworks hide the mechanism (chunking, fusion, reranking) that's
exactly what an interviewer probes. Cost: more code. Benefit: every line is
explainable.

## D2 — `.txt`/`.md`/`.pdf` (PDF is text-extraction only)
We support `.txt`, `.md`, and `.pdf`. PDFs are run through `pypdf` to pull their
text layer page-by-page, then fed into the *same* normalize + token-aware
chunking path as txt/md — no separate PDF chunking logic. This adds the most
common real-world document format at low cost.

Deliberate scope boundaries (the parts of PDF that are extraction noise
orthogonal to retrieval quality, cf. the original txt/md-only rationale):
- **No OCR / scanned PDFs.** A PDF with no usable text layer is logged and
  skipped rather than emitting garbage chunks; we never rasterize-then-OCR.
- **No table reconstruction.** Tables come out as whatever linear text pypdf
  yields; we don't rebuild rows/columns.
- **No multi-column layout handling.** Reading order follows pypdf's extraction;
  we don't re-flow columns.

These stay out because they're document-extraction problems, not retrieval
problems — solving them wouldn't demonstrate anything about the retrieval layer,
which is the project's point.

## D3 — FAISS flat (exact) index, not HNSW/IVF
At portfolio corpus scale (thousands of chunks, not millions), exact search is
fast enough and returns ground-truth nearest neighbours. ANN indexes trade
recall for speed we don't need yet. Defensible default; swap is a config change.

## D4 — bge-small-en-v1.5 embeddings
Strong quality-per-byte on MTEB for its size; runs comfortably on CPU/MPS in
16GB. Small enough to embed a corpus quickly without a GPU.

## D5 — Hybrid (dense + sparse), fused with RRF
Dense captures semantics; sparse (BM25) captures exact terms, rare tokens, and
out-of-vocab names. RRF combines rankings without score normalization or tuning
— robust and parameter-light. This is the project's central signal.

## D6 — Cross-encoder reranking on a candidate pool
Bi-encoders are fast but coarse; cross-encoders are precise but slow. Standard
pattern: retrieve wide (RRF over ~50 candidates), rerank narrow to top-k. Best
of both — recall from retrieval, precision from reranking.

## D7 — Index persisted to disk
Embedding a corpus is the expensive step; doing it per-restart is wasteful and
unlike production. Persist FAISS + chunks, load on startup.

## D8 — Score provenance in the response
`RetrievedChunk` carries dense/sparse/rerank sub-scores alongside the final
score. Makes the pipeline inspectable and the demo legible — you can see *why*
a chunk ranked where it did.

## D9 — Token-aware sliding-window chunking (512 / 64)
Chunks are cut on *real token boundaries* from the embedding model's own
tokenizer (bge-small-en-v1.5), not characters or whitespace words. Reason: the
embedder has a fixed token budget (bge truncates at 512), so a chunk measured in
anything but its tokens can silently overflow and lose its tail at embed time.
Tokenizing with the model's tokenizer makes `chunk_size` a guarantee, not an
estimate.

Window: 512 tokens with 64 overlap (~12.5%). 512 matches the model's max
sequence length — the largest unit we can embed without truncation, so we waste
no context. The 64-token overlap carries sentence context across cut points so a
fact split by a boundary still appears whole in one chunk; ~12.5% is the common
sweet spot — enough to avoid boundary loss without inflating the index much
(step = 448 tokens). Both knobs live in `config.py`; this is a default, not a law.

We use the `tokenizers` library directly rather than `transformers`/AutoTokenizer
— bge ships a fast `tokenizer.json`, so we get identical tokenization without
pulling torch into the dependency tree. Normalization is deliberately minimal
(strip + collapse whitespace, drop empties); `.md` is treated as plain text, no
markdown parsing — that's extraction noise orthogonal to retrieval (cf. D2).

(Note: Phase 3 brings in sentence-transformers, which depends on `transformers`
and therefore `tokenizers`. The pin was aligned to that resolution — torch now
arrives anyway via the embedder, so the "no torch" benefit above is superseded;
the tokenizer choice still gives us exact, model-matched chunk boundaries.)

## D10 — IndexFlatIP over L2-normalized vectors = exact cosine
Embeddings are L2-normalized at embed time (`embed_texts`), and the index is a
`faiss.IndexFlatIP` (inner-product). For unit vectors, inner product *is* cosine
similarity — so flat-IP search returns exact cosine-nearest neighbours with no
score normalization step and scores that read naturally in [-1, 1] (~1 = very
similar). This pairs with D3 (flat/exact) and keeps dense_score directly
interpretable in the response (D8). bge is trained for cosine/IP retrieval, so
this is the metric the model expects.

Storage/model split is deliberate: `embedder` owns the model, `dense_index` owns
persistence + search. A `faiss_ids.json` sidecar maps index row -> chunk_id so
search results rehydrate to full chunks; the FAISS file itself stores only
vectors. Index and id map are loaded once and cached, and a rebuild clears the
cache.

## D11 — Device selection: MPS > CPU, never CUDA
The embedder probes `torch.backends.mps.is_available()` and uses MPS on Apple
Silicon, falling back to CPU. CUDA is never attempted — the project is pinned to
a MacBook Air M4 (16GB, CPU/MPS only). `faiss-cpu` ships a native arm64 macOS
wheel (1.14.3 installed cleanly), so no source build or fallback was needed; if a
future environment lacked the wheel, the fallback would be `conda install faiss`
or building from source, but that case hasn't arisen here.

## D12 — BM25 rebuilt in memory on startup, not persisted
The sparse index (`rank_bm25.BM25Okapi`) is rebuilt from `chunks.jsonl` on first
use rather than serialized to disk. Reason: rank_bm25 has no stable
serialization format — persisting it would mean pickling internal state, which is
brittle across library versions and not worth it. At portfolio scale (thousands
of chunks) tokenizing the corpus and constructing the index is milliseconds, so
the rebuild is effectively free. Contrast with the dense index (D7), which *is*
persisted because embedding is the genuinely expensive step. If the corpus ever
grew large enough that rebuild latency mattered, we'd persist the tokenized
corpus (cheap, stable) and reconstruct BM25 from it — not pickle the object.

Tokenization is one documented function (`tokenize`): lowercase, split on
non-alphanumeric, drop empties — no stemming, no stopwords. The *same* function
tokenizes documents and queries so they share a vocabulary, and keeping it in one
place makes the lexical contract defensible. `search` returns the identical
`list[(chunk_id, score)]` shape as `dense_index.search` so Phase 5 (RRF) can fuse
both retrievers without special-casing either.

## D13 — RRF over weighted score fusion; k_rrf = 60
We fuse dense and sparse with Reciprocal Rank Fusion, combining on **rank**, not
raw score: `score(d) = Σ_r 1 / (k_rrf + rank_r(d))`.

Why not normalize-and-add raw scores? Because the two scores aren't on the same
scale and never will be: cosine similarity is bounded ~0..1, BM25 is unbounded
and corpus-dependent (it grew to ~4 on one of our test queries). Weighted fusion
of raw scores therefore needs (a) per-corpus normalization and (b) a weight to
tune — both of which drift as the corpus changes and turn into magic numbers you
can't defend. RRF throws the magnitudes away and keeps only the ordering, so a
document ranked #1 by either retriever contributes the same amount regardless of
whether that retriever's scores happen to be big or small. The result is robust
to scale differences, needs no normalization, and has no per-corpus tuning — it
just works across corpora. This is the project's central signal (cf. D5), so the
parameter-light, defensible choice matters most here.

What k_rrf does: it's a rank-smoothing constant in the denominator. With k=60,
rank 1 contributes 1/61 ≈ 0.0164 and rank 2 contributes 1/62 ≈ 0.0161 — a small
gap. A *small* k would make the #1 spot dominate (winner-take-all); a *large* k
flattens the curve so deeper ranks still matter and agreement across retrievers
(appearing in both lists, even at modest ranks) wins out. 60 is the value from
the original RRF paper (Cormack et al., 2009) and the community default — it
biases toward rewarding consensus over any single retriever's top pick, which is
exactly the hybrid behavior we want. Lives in `config.py` as `rrf_k`.

Implementation note: `reciprocal_rank_fusion` takes a *list of ranked lists*, not
a hard-coded dense+sparse pair. Retrievers that don't return a document
contribute nothing for it (no penalty term). This keeps the retriever set
open-ended — Phase 6 reranking slots in as just another stage in the pipeline
without changing the fusion math.

## D14 — Cross-encoder rerank on the fused pool (recall then precision)
Final stage: a cross-encoder (BAAI/bge-reranker-base) rescores the fused
candidate pool and we keep the top-k by rerank_score. This implements the
retrieve-wide-rerank-narrow pattern promised in D6.

Bi-encoder vs cross-encoder. The retrievers (dense embedder, BM25) are
*bi-encoders* in spirit: query and document are encoded independently, then
compared by a cheap similarity. That independence is what makes them fast enough
to score a whole corpus and gives good **recall** — but it's also their ceiling,
because the model never sees the query and the document *together*. A
cross-encoder takes the (query, chunk) pair as a single input, so attention can
relate specific query words to specific document words and judge actual
relevance, not just vector proximity. That gives much higher **precision** — at a
cost: there's no precomputable document vector, so every candidate is a full
model forward pass at query time.

Why on the fused pool, not the raw corpus. Cross-encoding is O(candidates) model
passes per query — fine for ~50 fused candidates, ruinous for the whole corpus
(and it scales with corpus size, defeating the point of an index). So the cheap,
high-recall retrievers + RRF do the wide filtering down to a small, likely-
relevant pool, and the expensive, high-precision reranker does the final ordering
on just that pool. Recall from retrieval, precision from reranking — neither
stage is asked to do the other's job. Our demo query shows the payoff: RRF left
the two contested docs tied, and the cross-encoder broke the tie correctly,
promoting `tcp_protocol` (the doc that actually matches "reliable ordered
delivery") over the `espresso` distractor.

Mechanics: the model is a lazy module-level singleton (loaded once, not per
request), CPU/MPS only via the embedder's `_select_device` (no CUDA). `rerank`
sets `rerank_score` and makes it the final `score`, leaving dense/sparse scores
intact for provenance (D8). The stage is gated by `rerank_enabled` (default True)
so Phase 7 can benchmark off vs on; with it off, the pipeline returns the
RRF-ranked top-k unchanged.

## D15 — Redis cache, best-effort with graceful degradation
`/query` caches results in Redis keyed by `(normalized query, top_k,
rerank_enabled)`; a hit skips the whole pipeline, which is where ~all latency
lives (D14: rerank dominates, embedding second, search/fusion negligible). The
key normalizes the query (lowercase + whitespace-collapse) so trivially different
spellings share an entry, and includes `top_k`/`rerank_enabled` because changing
either changes the results — caching across them would serve wrong answers.

Crucially, **Redis is an accelerator, not a dependency**. Every cache operation is
wrapped so that if Redis is unreachable, it degrades to a no-op (logged once) and
the request runs uncached rather than 500ing. Rationale: the core retrieval path
is fully local and offline-capable (a hard constraint of the project) — bolting a
*required* network service onto it would break that promise and add an
availability dependency for what is purely an optimization. So a dead cache costs
latency, never correctness or uptime. `cache_enabled` can also turn it off
entirely (useful for the eval harness and benchmarking), and TTL is configurable
(`cache_ttl_seconds`, default 1h) so a corpus/index rebuild's stale entries
expire on their own.

## D16 — Eval on a clustered corpus; honest metrics over a flattering table
The eval harness (`app/eval/`) scores four configurations — dense, sparse, fused,
fused+rerank — with recall@k and MRR over a labeled query set tagged
semantic / lexical / adversarial.

The non-obvious design choice is the *corpus*. An early 5-document corpus of
topically-distinct docs made every method score ~1.0: with no overlap, any
retriever ranks the one relevant doc first trivially, so the stages can't be
told apart. That's a measurement artifact, not a finding. The corpus was grown to
18 docs arranged in **overlapping clusters** (TCP/UDP/HTTP/DNS;
black-holes/neutron-stars/supernova/Neptune; photosynthesis/respiration/
mitochondria/DNA; etc.) precisely so retrievers have near-neighbours to confuse —
which is where fusion and reranking have room to help. Adversarial queries target
those confusable pairs.

We report the numbers honestly rather than engineering a table where each stage
strictly beats the last. On this corpus recall@1 ties across the strong methods;
the pipeline's edge shows up in **ranking quality (MRR) and recall@3**, and in the
per-kind view (sparse-only alone drops on semantic paraphrases; only fused+rerank
reaches recall@3 = 1.0 on adversarial queries). The point of the eval is to make
each stage's contribution *legible and defensible*, not to manufacture a winner —
a fabricated table falls apart the moment someone re-runs it.