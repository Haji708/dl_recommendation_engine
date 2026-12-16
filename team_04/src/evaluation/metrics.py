"""Deterministic binary-relevance ranking metrics: Recall@K, NDCG@K, MAP@K.

    predictions  {customer_idx: [article_idx, ...]}   best first
    ground_truth {customer_idx: [article_idx, ...]}   relevant items G_u

Every user in `ground_truth` with a non-empty G_u counts in the average; a user
with no predictions scores 0. Predictions for any other user are ignored.
Article index 0 (padding) is dropped and repeated predictions are removed,
keeping the first occurrence, BEFORE the list is cut to K.

From the data loaders:

    t = api.load_targets("val")
    ground_truth = dict(zip(t["customer_idx"].to_list(), t["articles"].to_list()))
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence

PAD = 0

Predictions = Mapping[int, Sequence[int]]
GroundTruth = Mapping[int, Iterable[int]]


def _top_k(items: Sequence[int], k: int) -> list[int]:
    """First k distinct non-padding items, in their original rank order."""
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        if item == PAD or item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) == k:
            break
    return out


def _mean_over_users(
    predictions: Predictions,
    ground_truth: GroundTruth,
    k: int,
    score: Callable[[list[int], set[int], int], float],
) -> float:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    scores = []
    for user, items in ground_truth.items():
        relevant = set(items) - {PAD}
        if relevant:
            scores.append(score(_top_k(predictions.get(user, ()), k), relevant, k))
    if not scores:
        raise ValueError("ground_truth has no user with a relevant item")
    return math.fsum(scores) / len(scores)


def _recall(top: list[int], relevant: set[int], k: int) -> float:
    return sum(item in relevant for item in top) / len(relevant)


def _ndcg(top: list[int], relevant: set[int], k: int) -> float:
    dcg = math.fsum(1 / math.log2(i + 1) for i, item in enumerate(top, 1) if item in relevant)
    idcg = math.fsum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def _average_precision(top: list[int], relevant: set[int], k: int) -> float:
    hits, total = 0, 0.0
    for i, item in enumerate(top, 1):
        if item in relevant:
            hits += 1
            total += hits / i  # Precision@i
    return total / min(len(relevant), k)


def recall_at_k(predictions: Predictions, ground_truth: GroundTruth, k: int) -> float:
    """Mean of |top-K ∩ G_u| / |G_u|."""
    return _mean_over_users(predictions, ground_truth, k, _recall)


def ndcg_at_k(predictions: Predictions, ground_truth: GroundTruth, k: int = 12) -> float:
    """Mean NDCG@K; the ideal list holds min(|G_u|, K) hits."""
    return _mean_over_users(predictions, ground_truth, k, _ndcg)


def map_at_k(predictions: Predictions, ground_truth: GroundTruth, k: int = 12) -> float:
    """Mean AP@K with the H&M denominator min(|G_u|, K). MAP@12 is the primary metric."""
    return _mean_over_users(predictions, ground_truth, k, _average_precision)
