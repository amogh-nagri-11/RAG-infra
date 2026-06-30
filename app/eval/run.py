"""Evaluation harness: recall@k and MRR per retrieval stage.

Runs the labeled query set (`dataset.CASES`) through four configurations and
prints a metrics table, so each stage's contribution is visible:

    dense-only  ->  sparse-only  ->  fused (RRF)  ->  fused + rerank

    python -m app.eval.run

Metrics
  recall@k : fraction of a query's relevant chunks that appear in the top-k.
  MRR      : mean reciprocal rank of the first relevant chunk (1/rank), 0 if
             never retrieved. Rewards ranking the right chunk *higher*, which is
             where reranking is expected to pay off even when recall is saturated.
"""

from __future__ import annotations

from app.config import settings
from app.eval.dataset import CASES, EvalCase
from app.retrieval import dense_index, reranker, sparse_index
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.pipeline import _hydrate

K_VALUES = (1, 3)


# --- ranking functions: each returns a ranked list of chunk_ids, best first ---

def _dense(query: str) -> list[str]:
    return [cid for cid, _ in dense_index.search(query, settings.candidate_pool)]


def _sparse(query: str) -> list[str]:
    return [cid for cid, _ in sparse_index.search(query, settings.candidate_pool)]


def _fused(query: str) -> list[str]:
    dense_hits = dense_index.search(query, settings.candidate_pool)
    sparse_hits = sparse_index.search(query, settings.candidate_pool)
    return [cid for cid, _ in reciprocal_rank_fusion([dense_hits, sparse_hits])]


def _fused_rerank(query: str) -> list[str]:
    dense_hits = dense_index.search(query, settings.candidate_pool)
    sparse_hits = sparse_index.search(query, settings.candidate_pool)
    fused = reciprocal_rank_fusion([dense_hits, sparse_hits])
    candidates = _hydrate(fused, dict(dense_hits), dict(sparse_hits))
    return [c.chunk_id for c in reranker.rerank(query, candidates)]


METHODS = {
    "dense-only": _dense,
    "sparse-only": _sparse,
    "fused (RRF)": _fused,
    "fused+rerank": _fused_rerank,
}


# --- metrics ---

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top_k = set(ranked[:k])
    return len(top_k & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


def evaluate(method, cases: list[EvalCase]) -> dict[str, float]:
    recalls = {k: [] for k in K_VALUES}
    rrs = []
    for case in cases:
        ranked = method(case.query)
        for k in K_VALUES:
            recalls[k].append(recall_at_k(ranked, case.relevant, k))
        rrs.append(reciprocal_rank(ranked, case.relevant))
    metrics = {f"recall@{k}": sum(v) / len(v) for k, v in recalls.items()}
    metrics["MRR"] = sum(rrs) / len(rrs)
    return metrics


def _print_table(title: str, cases: list[EvalCase]) -> None:
    metric_names = [f"recall@{k}" for k in K_VALUES] + ["MRR"]
    header = f"{'method':<16}" + "".join(f"{m:>12}" for m in metric_names)
    print(f"{title}  (n={len(cases)})")
    print(header)
    print("-" * len(header))
    for name, method in METHODS.items():
        m = evaluate(method, cases)
        row = f"{name:<16}" + "".join(f"{m[col]:>12.3f}" for col in metric_names)
        print(row)
    print()


def main() -> None:
    kinds = sorted({c.kind for c in CASES})
    print(f"Eval over {len(CASES)} labeled queries "
          f"({', '.join(f'{sum(c.kind == k for c in CASES)} {k}' for k in kinds)})\n")

    _print_table("ALL QUERIES", CASES)
    # Per-kind: on this small corpus the easy queries are saturated, so the
    # adversarial subset is where fusion + rerank visibly beat either retriever.
    for kind in kinds:
        subset = [c for c in CASES if c.kind == kind]
        _print_table(f"{kind.upper()} ONLY", subset)


if __name__ == "__main__":
    main()
