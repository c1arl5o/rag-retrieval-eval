"""Retrieval metrics, computed against MultiHop-RAG gold chunk sets.

All functions take:
  retrieved : list[str]  -- chunk ids, best-first (the full ranked list)
  relevant  : set[str]   -- gold chunk ids for the query

Set-based relevance with binary gains (a query may have several gold chunks).
Queries with an empty `relevant` set (null-type) return None and MUST be
excluded from aggregation — see CLAUDE.md.

These are implemented from scratch on purpose: transparent, version-stable,
and unit-tested (tests/test_metrics.py) so the thesis numbers are defensible.
"""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    hits = sum(1 for d in retrieved[:k] if d in relevant)
    return hits / len(relevant)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    for i, d in enumerate(retrieved):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def aggregate(
    per_query: list[dict],
    k_values: list[int],
    by_type: bool = True,
) -> dict:
    """Mean each metric over queries, overall and (optionally) per question type.

    `per_query` items: {"retrieved": [...], "relevant": set(...), "qtype": str}.
    None values (null-type queries) are dropped before averaging.
    """
    rows = [q for q in per_query if q["relevant"]]  # drop null-type

    def block(items: list[dict]) -> dict:
        out: dict[str, float] = {}
        for k in k_values:
            out[f"recall@{k}"] = mean(recall_at_k(q["retrieved"], q["relevant"], k) for q in items)
            out[f"ndcg@{k}"] = mean(ndcg_at_k(q["retrieved"], q["relevant"], k) for q in items)
        out["mrr"] = mean(reciprocal_rank(q["retrieved"], q["relevant"]) for q in items)
        out["n_queries"] = len(items)
        return out

    result = {"overall": block(rows)}
    if by_type:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for q in rows:
            grouped[q["qtype"]].append(q)
        result["by_type"] = {t: block(items) for t, items in sorted(grouped.items())}
    return result
