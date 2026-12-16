"""Metrics, baselines and slices against values worked out by hand.

No data and no polars needed.
Run: python -m pytest tests/test_eval.py -v
"""
from __future__ import annotations

from datetime import date, timedelta
from math import log2

import pytest

from src.evaluation.baselines import PopularityBaseline, RecentPurchaseBaseline, recent_items
from src.evaluation.metrics import map_at_k, ndcg_at_k, recall_at_k
from src.evaluation.slices import item_slices, user_slices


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


# ---------- popularity baseline ----------

CUTOFF = date(2020, 9, 9)

ITEMS = {
    "article_idx": [0, 1, 2, 3, 4, 5],
    "sales_1w": [99, 5, 9, 5, 0, 1],
    "sales_hist": [99, 50, 10, 60, 70, 1],
}


def history(*sales):
    """history((days before the cutoff, article_idx, units), ...) as row dicts."""
    return [{"t_dat": CUTOFF - timedelta(days=d), "article_idx": a} for d, a, n in sales for _ in range(n)]


def test_popularity_1w_uses_sales_1w_with_tie_break():
    # 2 sells most; 1 and 3 tie at 5; padding and the unsold article 4 are left out
    assert PopularityBaseline().fit(items=ITEMS).top() == [2, 1, 3, 5]


def test_popularity_26w_uses_sales_hist():
    assert PopularityBaseline("26w").fit(items=ITEMS).top(3) == [4, 3, 1]


def test_popularity_tie_break_ignores_row_order():
    items = {"article_idx": [9, 3, 7], "sales_1w": [4, 4, 4]}
    assert PopularityBaseline().fit(items=items).top() == [3, 7, 9]


def test_popularity_1w_falls_back_to_last_7_days():
    # day 7 is inside the window, day 8 is not
    rows = history((1, 1, 2), (7, 2, 3), (8, 3, 10))
    items = {"article_idx": [1, 2, 3], "sales_hist": [2, 3, 10]}
    assert PopularityBaseline().fit(items=items, history=rows, cutoff=CUTOFF).top() == [2, 1]


def test_popularity_n_weeks_never_reads_the_cutoff_or_later():
    # article 9 sells on the cutoff day and after it: it must not appear
    rows = history((0, 9, 50), (-3, 9, 50), (1, 1, 1), (14, 2, 2), (15, 3, 40))
    model = PopularityBaseline(n_weeks=2).fit(items=ITEMS, history=rows, cutoff=CUTOFF)
    assert model.top() == [2, 1]


def test_popularity_predict_gives_every_user_the_same_list():
    preds = PopularityBaseline().fit(items=ITEMS).predict([10, 11], n=2)
    assert preds == {10: [2, 1], 11: [2, 1]}


def test_popularity_bad_arguments():
    with pytest.raises(ValueError):
        PopularityBaseline("4w")
    with pytest.raises(ValueError):
        PopularityBaseline(n_weeks=0)
    with pytest.raises(ValueError):
        PopularityBaseline("26w").fit(items={"article_idx": [1], "sales_1w": [1]})
    with pytest.raises(ValueError):
        PopularityBaseline(n_weeks=1).fit(history=history((1, 1, 1)))  # no cutoff
    with pytest.raises(RuntimeError):
        PopularityBaseline().top()


class Column(list):
    def to_list(self):
        return list(self)


class Frame:
    """The part of a polars DataFrame that the baselines use."""

    def __init__(self, **columns):
        self.columns = list(columns)
        self._data = columns

    def __getitem__(self, name):
        return Column(self._data[name])


class FakeData:
    """Stands in for src.data.api and records the history requests."""

    def __init__(self, items):
        self.items = items
        self.history_weeks = []

    def load_item_features(self, split, variant=None):
        return self.items

    def load_history(self, split, variant=None, history_weeks="config"):
        self.history_weeks.append(history_weeks)
        return history((1, 7, 2), (200, 8, 5))

    def get_cutoff(self, split):
        return CUTOFF

    def load_targets(self, split, variant=None):
        return Frame(customer_idx=[1, 2])

    def load_user_sequences(self, split, variant=None):
        return Frame(customer_idx=[1], seq=[[3, 4]])


def test_fit_split_prefers_item_features():
    data = FakeData(Frame(article_idx=[1, 2], sales_1w=[1, 3]))
    assert PopularityBaseline().fit_split("val", data).top() == [2, 1]
    assert data.history_weeks == []


def test_fit_split_history_window():
    data = FakeData(Frame(article_idx=[1]))  # no sales columns
    assert PopularityBaseline().fit_split("val", data).top() == [7]
    # a window longer than the loader's 26 weeks must be requested explicitly
    assert PopularityBaseline(n_weeks=30).fit_split("val", data).top() == [8, 7]
    assert data.history_weeks == [1, 30]


# ---------- recent-purchase baseline ----------


def popular(*ranked):
    """A fitted popularity baseline with this ranking."""
    items = {"article_idx": list(ranked), "sales_1w": list(range(len(ranked), 0, -1))}
    return PopularityBaseline().fit(items=items)


def test_recent_reads_from_the_end_and_deduplicates():
    assert recent_items([1, 2, 3, 2, 4, 1]) == [1, 4, 2, 3]
    assert recent_items([0, 0, 5]) == [5]
    assert recent_items(None) == []


def test_recent_keeps_only_the_last_12_distinct():
    assert recent_items(list(range(1, 21))) == list(range(20, 8, -1))


def test_recent_backfill_skips_own_items():
    model = RecentPurchaseBaseline(popular(20, 10, 30, 40))
    preds = model.predict([1], {"customer_idx": [1], "seq": [[10, 11, 10]]}, n=4)
    assert preds == {1: [10, 11, 20, 30]}


def test_recent_full_history_needs_no_backfill():
    model = RecentPurchaseBaseline(popular(99))
    preds = model.predict([1], {"customer_idx": [1], "seq": [list(range(1, 14))]})
    assert preds == {1: list(range(13, 1, -1))}


def test_recent_cold_user_gets_popularity():
    # user 1 has no sequence row, user 2 an empty one
    model = RecentPurchaseBaseline(popular(7, 8, 9))
    preds = model.predict([1, 2], {"customer_idx": [2], "seq": [[]]}, n=2)
    assert preds == {1: [7, 8], 2: [7, 8]}


def test_recent_predict_split():
    data = FakeData(Frame(article_idx=[1, 2], sales_1w=[1, 3]))
    preds = RecentPurchaseBaseline().predict_split("val", data)
    assert preds == {1: [4, 3, 2, 1], 2: [2, 1]}


# ---------- slices ----------

# one user per activity bucket except "20+", which stays empty
TARGETS = {
    "customer_idx": [1, 2, 3],
    "articles": [[10, 11], [12], [13, 14]],
    "activity_bucket": ["0", "1-4", "5-19"],
    "is_cold_user": [True, False, False],
    "is_cold_user_window": [True, True, False],
}
PREDS = {1: [10, 11], 2: [99, 12]}  # user 3 has no predictions


def test_user_slices_counts():
    out = user_slices(PREDS, TARGETS)
    counts = {name: {g: (v["n"], v["n_pairs"]) for g, v in groups.items()} for name, groups in out.items()}
    assert counts == {
        "activity_bucket": {"0": (1, 2), "1-4": (1, 1), "5-19": (1, 2), "20+": (0, 0)},
        "is_cold_user": {"true": (1, 2), "false": (2, 3)},
        "is_cold_user_window": {"true": (2, 3), "false": (1, 2)},
    }


def test_user_slices_metrics():
    out = user_slices(PREDS, TARGETS, extra_recall_ks=(100,))
    buckets = out["activity_bucket"]
    assert buckets["0"]["map@12"] == 1.0
    assert buckets["1-4"]["map@12"] == pytest.approx(1 / 2)
    assert buckets["1-4"]["ndcg@12"] == pytest.approx(1 / log2(3))
    assert buckets["5-19"]["recall@100"] == 0.0
    assert buckets["20+"]["map@12"] is None
    # warm users: user 2 (AP 0.5) and user 3 (AP 0)
    assert out["is_cold_user"]["false"]["map@12"] == pytest.approx(0.25)


def test_user_slices_rejects_unknown_bucket():
    with pytest.raises(ValueError):
        user_slices(PREDS, {**TARGETS, "activity_bucket": ["0", "1-4", "21+"]})


def test_item_slices_are_pair_level():
    # user 1 has warm articles 1, 2 and cold article 3; user 2 has one cold article
    pairs = {
        "customer_idx": [1, 1, 1, 2],
        "article_idx": [1, 2, 3, 4],
        "is_cold_item": [False, False, True, True],
        "is_cold_item_window": [False, True, True, True],
    }
    out = item_slices({1: [1, 3, 50]}, pairs)
    # pooled over pairs: 1 of 2 cold pairs is hit, 1 of 2 warm pairs
    assert out["is_cold_item"]["true"] == {"n": 2, "hits@12": 1, "recall@12": 0.5}
    assert out["is_cold_item"]["false"] == {"n": 2, "hits@12": 1, "recall@12": 0.5}
    assert out["is_cold_item_window"]["true"]["n"] == 3
    assert out["is_cold_item_window"]["true"]["recall@12"] == pytest.approx(1 / 3)
    assert out["is_cold_item_window"]["false"]["recall@12"] == 1.0


def test_item_slices_cut_off_and_empty_group():
    pairs = [{"customer_idx": 1, "article_idx": 5, "is_cold_item": False, "is_cold_item_window": False}]
    out = item_slices({1: [0, 4, 4, 5]}, pairs, ks=(1, 2))
    assert out["is_cold_item"]["false"] == {"n": 1, "hits@1": 0, "recall@1": 0.0, "hits@2": 1, "recall@2": 1.0}
    assert out["is_cold_item"]["true"] == {"n": 0, "hits@1": 0, "recall@1": None, "hits@2": 0, "recall@2": None}
