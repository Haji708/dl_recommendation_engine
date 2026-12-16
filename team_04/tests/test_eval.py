"""Ranking metrics against values worked out by hand. No data needed.

Run: python -m pytest tests/test_eval.py -v
"""
from __future__ import annotations

from math import log2

import pytest

from src.evaluation.metrics import map_at_k, ndcg_at_k, recall_at_k


def scores(preds, truth, k=12):
    """(recall, ndcg, map) at k."""
    return (recall_at_k(preds, truth, k), ndcg_at_k(preds, truth, k), map_at_k(preds, truth, k))


def test_perfect_ranking():
    assert scores({1: [1, 2, 3]}, {1: [1, 2, 3]}) == pytest.approx((1.0, 1.0, 1.0))


def test_partial_hits():
    # hits at ranks 1 and 3, item 30 is missed
    recall = 2 / 3
    ndcg = (1 + 1 / log2(4)) / (1 + 1 / log2(3) + 1 / log2(4))
    ap = (1 / 1 + 2 / 3) / 3  # = 5/9
    assert scores({1: [10, 99, 20, 98]}, {1: [10, 20, 30]}) == pytest.approx((recall, ndcg, ap))


def test_more_than_12_relevant_items_all_slots_hit():
    # |G_u| = 20: recall is capped at 12/20, NDCG and AP use min(20, 12) = 12
    preds = {1: list(range(1, 13))}
    truth = {1: list(range(1, 21))}
    assert scores(preds, truth) == pytest.approx((12 / 20, 1.0, 1.0))


def test_more_than_12_relevant_items_half_slots_hit():
    preds = {1: [1, 2, 3, 4, 5, 6, 101, 102, 103, 104, 105, 106]}
    truth = {1: list(range(1, 21))}
    ndcg = sum(1 / log2(i + 1) for i in range(1, 7)) / sum(1 / log2(i + 1) for i in range(1, 13))
    assert scores(preds, truth) == pytest.approx((6 / 20, ndcg, 6 / 12))


def test_predictions_beyond_k_are_ignored():
    assert scores({1: [7, 8, 1]}, {1: [1]}, k=2) == (0.0, 0.0, 0.0)


def test_duplicate_predictions_count_once():
    # [1, 1, 1, 2] becomes [1, 2]; deduplication happens before the cut to k
    preds, truth = {1: [1, 1, 1, 2]}, {1: [1, 2]}
    assert scores(preds, truth) == pytest.approx((1.0, 1.0, 1.0))
    assert scores(preds, truth, k=2) == pytest.approx((1.0, 1.0, 1.0))


def test_duplicates_keep_first_rank():
    # [9, 5, 9, 1] becomes [9, 5, 1]: the only hit is at rank 3
    assert scores({1: [9, 5, 9, 1]}, {1: [1]}) == pytest.approx((1.0, 1 / log2(4), 1 / 3))


def test_padding_zero_is_removed():
    # [0, 0, 1, 0, 2] becomes [1, 2]
    assert scores({1: [0, 0, 1, 0, 2]}, {1: [1, 2]}, k=2) == pytest.approx((1.0, 1.0, 1.0))


def test_padding_zero_in_ground_truth_is_not_relevant():
    assert scores({1: [1]}, {1: [0, 1]}) == pytest.approx((1.0, 1.0, 1.0))


@pytest.mark.parametrize("preds", [{1: [1]}, {1: [1], 2: []}], ids=["no-row", "empty-list"])
def test_cold_user_stays_in_denominator(preds):
    assert scores(preds, {1: [1], 2: [5]}) == pytest.approx((0.5, 0.5, 0.5))


def test_users_outside_ground_truth_are_ignored():
    assert scores({1: [1], 99: [5]}, {1: [1]}) == pytest.approx((1.0, 1.0, 1.0))


def test_user_without_relevant_items_is_not_averaged():
    assert scores({1: [1], 2: [5]}, {1: [1], 2: []}) == pytest.approx((1.0, 1.0, 1.0))


def test_k12_versus_k100():
    # item 1 at rank 1, item 50 at rank 20
    preds = {1: [1, *range(1000, 1018), 50]}
    truth = {1: [1, 50]}
    ideal = 1 + 1 / log2(3)
    assert scores(preds, truth, k=12) == pytest.approx((0.5, 1 / ideal, 1 / 2))
    assert scores(preds, truth, k=100) == pytest.approx((1.0, (1 + 1 / log2(21)) / ideal, (1 + 2 / 20) / 2))


def test_default_k_is_12():
    preds = {1: [*range(1000, 1012), 1]}  # the hit is at rank 13
    assert ndcg_at_k(preds, {1: [1]}) == 0.0
    assert map_at_k(preds, {1: [1]}) == 0.0


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k, map_at_k])
def test_invalid_input_raises(metric):
    with pytest.raises(ValueError):
        metric({1: [1]}, {1: [1]}, 0)
    with pytest.raises(ValueError):
        metric({1: [1]}, {}, 12)
