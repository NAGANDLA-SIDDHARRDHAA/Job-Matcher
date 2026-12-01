"""Ranking metrics, written from scratch (no numpy, no sklearn).

All functions take LABELS, not ids:
  ranked_labels = the labels of a variant's top results, best first (position 1 first);
  pool_labels   = the labels of EVERY item in the query's pool (all variants' results together).
A label is 0 (not relevant), 1 (partly) or 2 (clearly). "Relevant" means label >= min_label.
"""
import math

K = 10


def dcg(labels, k: int = K) -> float:
    """Discounted cumulative gain of the first k labels: sum of (2**label - 1) / log2(position + 1),
    positions counted from 1."""
    return sum((2 ** lab - 1) / math.log2(pos + 1) for pos, lab in enumerate(labels[:k], start=1))


def ndcg_at_k(ranked_labels, pool_labels, k: int = K):
    """DCG of the ranking divided by the ideal DCG: the best k labels of the WHOLE pool, sorted by
    label descending. None when the ideal DCG is 0 (nothing in the pool has a label above 0)."""
    ideal = dcg(sorted(pool_labels, reverse=True), k)
    if ideal == 0:
        return None
    return dcg(ranked_labels, k) / ideal


def mrr_at_k(ranked_labels, k: int = K, min_label: int = 1) -> float:
    """1 / position of the first relevant item within the first k, else 0.0."""
    for pos, lab in enumerate(ranked_labels[:k], start=1):
        if lab >= min_label:
            return 1.0 / pos
    return 0.0


def recall_at_k(ranked_labels, pool_labels, k: int = K, min_label: int = 1):
    """POOL recall: relevant items in the first k divided by relevant items in the whole pool of this
    query (not in the whole index). None when the pool holds no relevant item."""
    total = sum(1 for lab in pool_labels if lab >= min_label)
    if total == 0:
        return None
    return sum(1 for lab in ranked_labels[:k] if lab >= min_label) / total
