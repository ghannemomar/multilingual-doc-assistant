"""Tests des métriques de retrieval."""
import pytest

from src.evaluation.metrics import aggregate, first_relevant_rank, mrr_at_k, recall_at_k


def test_first_relevant_rank():
    assert first_relevant_rank([False, True, True]) == 2
    assert first_relevant_rank([False, False]) is None


def test_recall_at_k():
    rel = [False, False, True, False]
    assert recall_at_k(rel, 1) == 0.0
    assert recall_at_k(rel, 3) == 1.0


def test_mrr_at_k():
    assert mrr_at_k([True]) == 1.0
    assert mrr_at_k([False, False, False, True]) == 0.25
    assert mrr_at_k([False] * 10 + [True], k=10) == 0.0


def test_aggregate():
    rels = [[True, False], [False, True], [False, False]]
    m = aggregate(rels, ks=(1, 2), mrr_k=10)
    assert m["recall@1"] == pytest.approx(1 / 3)
    assert m["recall@2"] == pytest.approx(2 / 3)
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert m["n"] == 3


def test_aggregate_empty():
    assert aggregate([])["n"] == 0
