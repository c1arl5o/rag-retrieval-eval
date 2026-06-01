"""The three retrieval pipelines. Each returns a ranked list of chunk ids.

P1 dense            -> dense.search
P2 hybrid           -> RRF(dense candidates, bm25 candidates)
P3 hybrid + rerank  -> P2 candidates re-scored by a cross-encoder

`dense` and `bm25` are the index objects from rag_eval.index; they share the
SAME corpus/chunks. Only the composition below changes between pipelines, which
is what makes the comparison clean.
"""
from __future__ import annotations

from collections import defaultdict


def rrf_fuse(rankings: list[list[str]], rrf_k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion (Cormack et al., 2009)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] += 1.0 / (rrf_k + rank + 1)
    return [doc for doc, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def p1_dense(query: str, dense, candidate_k: int) -> list[str]:
    return [cid for cid, _ in dense.search(query, candidate_k)]


def p2_hybrid(query: str, dense, bm25, candidate_k: int, rrf_k: int = 60) -> list[str]:
    dense_ids = [cid for cid, _ in dense.search(query, candidate_k)]
    bm25_ids = [cid for cid, _ in bm25.search(query, candidate_k)]
    return rrf_fuse([dense_ids, bm25_ids], rrf_k=rrf_k)


def p3_rerank(
    query: str,
    dense,
    bm25,
    reranker,            # rag_eval.index.CrossEncoderReranker
    chunk_text: dict[str, str],
    candidate_k: int,
    rrf_k: int = 60,
) -> list[str]:
    fused = p2_hybrid(query, dense, bm25, candidate_k, rrf_k)[:candidate_k]
    return reranker.rerank(query, fused, chunk_text)
