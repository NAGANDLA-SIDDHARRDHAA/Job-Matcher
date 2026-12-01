"""Metric functions: every expected number is written out by hand. No database, no network."""
import math

import pytest

from eval.metrics import dcg, mrr_at_k, ndcg_at_k, recall_at_k

L3 = math.log2(3)


def test_dcg_hand_computed():
    # labels [2, 0, 1]: gains 3, 0, 1; discounts log2(2) = 1, log2(3), log2(4) = 2
    assert dcg([2, 0, 1]) == pytest.approx(3 / 1 + 0 / L3 + 1 / 2)
    assert dcg([]) == 0.0
    assert dcg([0, 0, 0]) == 0.0


def test_dcg_only_counts_first_k():
    assert dcg([1, 1, 1, 1], k=2) == pytest.approx(1 / 1 + 1 / L3)


def test_ndcg_worked_example():
    # ranking labels [2, 0, 1]; pool labels {2, 1, 0, 0, 2} -> ideal order [2, 2, 1, 0, 0]
    # DCG   = (2^2-1)/log2(2) + (2^0-1)/log2(3) + (2^1-1)/log2(4) = 3 + 0 + 0.5 = 3.5
    # IDCG  = 3/log2(2) + 3/log2(3) + 1/log2(4) = 3 + 1.892789 + 0.5 = 5.392789
    expected = 3.5 / (3 + 3 / L3 + 0.5)
    assert ndcg_at_k([2, 0, 1], [2, 1, 0, 0, 2]) == pytest.approx(expected)
    assert expected == pytest.approx(0.64901, abs=1e-5)


def test_ndcg_perfect_is_one():
    assert ndcg_at_k([2, 2, 1, 0], [0, 1, 2, 2, 0, 0]) == pytest.approx(1.0)


def test_ndcg_reversed_is_lower():
    pool = [2, 1, 0]
    best = ndcg_at_k([2, 1, 0], pool)
    worst = ndcg_at_k([0, 1, 2], pool)
    # reversed: 0 + 1/log2(3) + 3/log2(4) = 0.630930 + 1.5; ideal: 3 + 1/log2(3) + 0
    assert best == pytest.approx(1.0)
    assert worst == pytest.approx((1 / L3 + 1.5) / (3 + 1 / L3))
    assert worst < best


def test_ndcg_nothing_relevant_is_none():
    assert ndcg_at_k([0, 0], [0, 0, 0]) is None


def test_ndcg_ideal_uses_the_whole_pool_not_the_ranking():
    # The ranking found only a label-1 item, the pool also holds a label-2 item it missed.
    assert ndcg_at_k([1], [2, 1]) == pytest.approx(1 / (3 + 1 / L3))


def test_ndcg_ideal_is_cut_at_k():
    pool = [1] * 5
    assert ndcg_at_k([1, 1], pool, k=2) == pytest.approx(1.0)  # ideal over the best 2 only


def test_ndcg_ties_in_labels_do_not_matter():
    pool = [1, 1, 0]
    assert ndcg_at_k([1, 1, 0], pool) == ndcg_at_k([1, 1, 0], pool) == pytest.approx(1.0)
    assert ndcg_at_k([1, 0, 1], pool) < 1.0


def test_ndcg_ranking_shorter_than_k():
    assert ndcg_at_k([2], [2, 0]) == pytest.approx(1.0)


def test_mrr():
    assert mrr_at_k([0, 0, 1]) == pytest.approx(1 / 3)
    assert mrr_at_k([2, 0]) == 1.0
    assert mrr_at_k([0, 0, 0]) == 0.0
    assert mrr_at_k([]) == 0.0
    assert mrr_at_k([0, 1, 2], min_label=2) == pytest.approx(1 / 3)  # strict: first label 2
    assert mrr_at_k([0] * 10 + [2]) == 0.0  # position 11 is beyond k = 10
    assert mrr_at_k([0, 0, 2], k=2) == 0.0


def test_recall_is_pool_recall():
    # pool has 4 relevant (labels >= 1): [2, 1, 1, 2, 0, 0]; the top 3 hold 2 of them
    assert recall_at_k([2, 0, 1], [2, 1, 1, 2, 0, 0]) == pytest.approx(2 / 4)
    assert recall_at_k([2, 0, 1], [2, 1, 1, 2, 0, 0], min_label=2) == pytest.approx(1 / 2)
    assert recall_at_k([0, 0], [0, 0]) is None  # no relevant item in the pool
    assert recall_at_k([0, 0], [2, 0], min_label=1) == 0.0


def test_recall_counts_only_first_k():
    assert recall_at_k([0, 0, 1], [1, 1], k=2) == 0.0
    assert recall_at_k([0, 0, 1], [1, 1], k=3) == pytest.approx(1 / 2)
