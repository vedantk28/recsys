"""
src/model/metrics.py
─────────────────────
Retrieval metrics used in recommendation systems.

HR@K  (Hit Rate at K)
  = fraction of users for whom at least one of their positive items
    appears in the model's top-K recommendations.
  = mean(1 if any(pos_item in top_k_items) else 0)

NDCG@K  (Normalised Discounted Cumulative Gain at K)
  Rewards finding positives higher up the ranked list.
  An item at rank 1 contributes more than an item at rank 10.
  Normalised by the ideal DCG (as if all positives were at the top).

Why these metrics, not AUC?
  In a real system we show the user a list of K recommendations.
  AUC measures whether the model scores positives above negatives on
  average — it doesn't care about the top-K cutoff.  HR@K and NDCG@K
  directly measure what the user sees.  Amazon, Netflix, and YouTube
  all report NDCG@K as their primary offline metric.

Typical targets for MovieLens 1M:
  HR@10  ≈ 0.70   (decent two-tower baseline)
  NDCG@10 ≈ 0.42  (decent two-tower baseline)
  Better models (with features, re-ranking) can reach HR@10 > 0.85.
"""

import numpy as np


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """
    1 if any of the top-K recommended items is in the relevant set, else 0.

    Args:
        recommended: ranked list of item indices (index 0 = top recommendation)
        relevant   : set of item indices the user actually liked
        k          : cutoff

    Returns:
        1.0 or 0.0
    """
    top_k = set(recommended[:k])
    return 1.0 if top_k & relevant else 0.0


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """
    NDCG@K.  For binary relevance (each item is either relevant or not),
    this simplifies to:

        DCG@K  = sum( rel_i / log2(i + 2) for i in range(k) )
        IDCG@K = sum( 1     / log2(i + 2) for i in range(min(|R|, k)) )
        NDCG@K = DCG@K / IDCG@K

    where rel_i = 1 if recommended[i] is in relevant, else 0,
    and |R| is the number of relevant items.

    Args:
        recommended: ranked list of item indices
        relevant   : set of relevant items
        k          : cutoff

    Returns:
        NDCG score in [0.0, 1.0]
    """
    dcg  = sum(
        1.0 / np.log2(i + 2)
        for i, item in enumerate(recommended[:k])
        if item in relevant
    )
    n_relevant = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant))
    return dcg / idcg if idcg > 0 else 0.0


def compute_retrieval_metrics(
    all_recommended: list[list[int]],
    all_relevant: list[set[int]],
    k_values: list[int] = (10, 20, 50),
) -> dict[str, float]:
    """
    Compute HR@K and NDCG@K across all users.

    Args:
        all_recommended : list of ranked item lists, one per user
        all_relevant    : list of relevant item sets, one per user
        k_values        : list of K cutoffs to evaluate at

    Returns:
        dict like {"HR@10": 0.71, "NDCG@10": 0.43, "HR@20": 0.82, ...}
    """
    results = {}
    for k in k_values:
        hrs   = [hit_rate_at_k(rec, rel, k)
                 for rec, rel in zip(all_recommended, all_relevant)]
        ndcgs = [ndcg_at_k(rec, rel, k)
                 for rec, rel in zip(all_recommended, all_relevant)]
        results[f"HR@{k}"]   = float(np.mean(hrs))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs))
    return results