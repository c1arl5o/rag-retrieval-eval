"""Metrics correctness — the numbers in the thesis depend on these being right.
Run: pytest -q
"""
import math

from rag_eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d", "x"}          # 3 gold, 2 within top-4
    assert recall_at_k(retrieved, relevant, 4) == 2 / 3
    assert recall_at_k(retrieved, relevant, 1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 1 / 2
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_ndcg_perfect_and_partial():
    # all gold first -> perfect
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == 1.0
    # one gold at rank 2: dcg = 1/log2(3); idcg (1 gold) = 1/log2(2) = 1
    expected = (1 / math.log2(3)) / 1.0
    assert abs(ndcg_at_k(["x", "a"], {"a"}, 2) - expected) < 1e-9


def test_null_type_returns_none():
    assert recall_at_k(["a"], set(), 1) is None
    assert ndcg_at_k(["a"], set(), 1) is None
    assert reciprocal_rank(["a"], set()) is None
