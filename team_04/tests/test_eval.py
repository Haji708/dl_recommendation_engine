"""Metrics, baselines, slices and the CLI against values worked out by hand.

No data and no polars needed.
Run: python -m pytest tests/test_eval.py -v
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import warnings
from datetime import date, timedelta
from math import log2
from pathlib import Path

import pytest

from src.evaluation.baselines import PopularityBaseline, RecentPurchaseBaseline, recent_items
from src.evaluation.evaluate import main, to_predictions
from src.evaluation.metrics import map_at_k, ndcg_at_k, recall_at_k
from src.evaluation.plots import main as plots_main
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


# ---------- prediction tables ----------


def rows(*triples):
    """A prediction table from (customer_idx, article_idx, rank) triples."""
    users, articles, ranks = zip(*triples)
    return {"customer_idx": list(users), "article_idx": list(articles), "rank": list(ranks)}


def test_predictions_are_ordered_by_rank():
    table = rows((1, 30, 3), (2, 5, 1), (1, 10, 1), (1, 20, 2))
    assert to_predictions(table, [1, 2]) == {1: [10, 20, 30], 2: [5]}


def test_predictions_keep_missing_users_with_a_warning():
    with pytest.warns(UserWarning, match="2 of 3 target users"):
        preds = to_predictions(rows((1, 10, 1), (99, 10, 1)), [1, 2, 3])
    assert preds == {1: [10], 2: [], 3: []}


def test_predictions_drop_padding_and_repeats():
    table = rows((1, 0, 1), (1, 10, 4), (1, 20, 3), (1, 10, 2), (0, 7, 1))
    with pytest.warns(UserWarning) as caught:
        preds = to_predictions(table, [1])
    assert preds == {1: [10, 20]}
    assert [str(w.message) for w in caught] == [
        "dropped 2 row(s) with id 0",
        "dropped 1 repeated (customer_idx, article_idx) row(s)",
    ]


@pytest.mark.parametrize(
    "table",
    [
        {"customer_idx": [1], "article_idx": [10]},
        rows((1, 10, 0)),
        rows((1, -10, 1)),
        rows((1, 10.0, 1)),
        rows((1, None, 1)),
        rows((True, 10, 1)),
        rows((1, 10, True)),
        rows((1, 10, 1), (1, 20, 1)),
    ],
    ids=["no-rank-column", "rank-0", "negative-id", "float", "null", "bool-user", "bool-rank", "tied-rank"],
)
def test_predictions_reject_bad_tables(table):
    with pytest.raises(ValueError):
        to_predictions(table, [1])


# ---------- polars path: the same results as the loop over columns ----------


def outcome(table, users):
    """(result or error message, warning messages) of to_predictions."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = to_predictions(table, users)
        except ValueError as error:
            result = str(error)
    return result, [str(w.message) for w in caught]


@pytest.mark.parametrize("seed", range(5))
def test_polars_predictions_match_the_loop(seed):
    pl = pytest.importorskip("polars")
    rng = random.Random(seed)
    triples = []
    for user in range(0, 60):  # user 0 is padding; more users than buckets
        for rank in rng.sample(range(1, 40), rng.randint(0, 15)):
            triples.append((user, rng.randint(0, 25), rank))  # article 0 and repeats occur
    rng.shuffle(triples)
    table = rows(*triples)
    users = rng.sample(range(1, 80), 50)  # some without rows, some rows without a target
    expected = outcome(table, users)
    assert outcome(pl.DataFrame(table), users) == expected
    assert list(expected[0]) == users
    assert len(expected[1]) == 3  # padding, repeats and missing users were all exercised


@pytest.mark.parametrize(
    "table",
    [
        {"customer_idx": [1], "article_idx": [10]},
        rows((1, 10, 0)),
        rows((2, 10, 1), (1, -10, 1), (3, 10, 0)),
        rows((1, 10.0, 1)),
        rows((1, None, 1)),
        rows((True, 10, 1)),
        rows((1, 10, True)),
        rows((1, 10, 1), (1, 20, 1)),
        rows((17, 10, 1), (17, 20, 1), (2, 10, 3), (2, 20, 3)),
    ],
    ids=["no-rank", "rank-0", "negative-id", "float", "null", "bool-user", "bool-rank", "tie", "two-ties"],
)
def test_polars_predictions_reject_the_same_tables(table):
    pl = pytest.importorskip("polars")
    result, _ = outcome(pl.DataFrame(table), [1])
    assert isinstance(result, str)
    if len(table.get("customer_idx", [])) < 4:  # with two ties each path may name its own
        assert result == outcome(table, [1])[0]
    else:
        assert result == "customer_idx=2 has two articles with rank 3"


def test_polars_empty_predictions():
    pl = pytest.importorskip("polars")
    with pytest.warns(UserWarning, match="2 of 2 target users"):
        assert to_predictions(pl.DataFrame({"customer_idx": [], "article_idx": [], "rank": []}), [1, 2]) == {
            1: [],
            2: [],
        }


def test_recent_accepts_polars_sequences():
    pl = pytest.importorskip("polars")
    table = {"customer_idx": [1, 2, 3], "seq": [[10, 11], [12], [13]]}
    frame = pl.DataFrame(table, schema={"customer_idx": pl.UInt32, "seq": pl.List(pl.UInt32)})
    model = RecentPurchaseBaseline(popular(20, 30))
    users = [3, 1, 4]  # 2 is not asked for, 4 has no row
    expected = model.predict(users, table, n=3)
    assert model.predict(iter(users), frame, n=3) == expected == {3: [13, 20, 30], 1: [11, 10, 20], 4: [20, 30]}


# ---------- command line and run log ----------


class EvalData:
    """src.data.api for two users; records every call."""

    def __init__(self):
        self.calls = []

    def _record(self, name, split, variant):
        self.calls.append((name, split, variant))

    def load_targets(self, split, variant=None):
        self._record("targets", split, variant)
        return {
            "customer_idx": [1, 2],
            "articles": [[10], [20, 30]],
            "activity_bucket": ["0", "1-4"],
            "is_cold_user": [True, False],
            "is_cold_user_window": [True, False],
        }

    def load_target_pairs(self, split, variant=None):
        self._record("pairs", split, variant)
        return {
            "customer_idx": [1, 2, 2],
            "article_idx": [10, 20, 30],
            "is_cold_item": [False, False, True],
            "is_cold_item_window": [False, False, True],
        }

    def load_item_features(self, split, variant=None):
        self._record("items", split, variant)
        return {"article_idx": [10, 20, 40], "sales_1w": [5, 3, 1], "sales_hist": [5, 3, 1]}

    def load_user_sequences(self, split, variant=None):
        self._record("sequences", split, variant)
        return {"customer_idx": [2], "seq": [[30]]}


@pytest.fixture(autouse=True)
def no_data_env(monkeypatch):
    monkeypatch.delenv("RECSYS_DATA", raising=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("source", [["--baseline", "popularity_1w"], ["--preds", "p.parquet", "--model", "m"]])
def test_test_split_is_locked_before_any_read(source, tmp_path, capsys):
    data, reads = EvalData(), []
    with pytest.raises(SystemExit) as stop:
        main(["--split", "test", *source], data=data, read_table=reads.append, runs_dir=tmp_path)
    assert stop.value.code != 0
    assert "--confirm-test" in capsys.readouterr().err
    assert data.calls == [] and reads == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("flag", ["--con", "--confirm", "--confirm-tes"])
def test_abbreviated_flag_does_not_unlock_test(flag, tmp_path, capsys):
    data, reads = EvalData(), []
    with pytest.raises(SystemExit) as stop:
        main(["--split", "test", flag, "--baseline", "recent"], data=data, read_table=reads.append, runs_dir=tmp_path)
    assert stop.value.code != 0
    assert flag in capsys.readouterr().err
    assert data.calls == [] and reads == [] and list(tmp_path.iterdir()) == []


def test_test_split_lock_from_the_command_line():
    # the real entry point: it must stop before src.data (and polars) is needed
    done = subprocess.run(
        [sys.executable, "-m", "src.evaluation.evaluate", "--split", "test", "--baseline", "recent"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2
    assert "REFUSED" in done.stderr


def test_test_split_runs_with_the_flag(tmp_path):
    data = EvalData()
    path = main(["--split", "test", "--confirm-test", "--baseline", "popularity_1w"], data=data, runs_dir=tmp_path)
    assert path == tmp_path / "dev" / "test" / "popularity_1w.json"
    assert {call[1:] for call in data.calls} == {("test", "dev")}


def test_run_log_schema_and_values(tmp_path):
    path = main(["--baseline", "popularity_1w"], data=EvalData(), runs_dir=tmp_path)
    log = read(path)
    assert set(log) == {
        "model_name", "stage", "split", "data_variant", "seed", "timestamp_utc",
        "n_users", "n_target_pairs", "overall", "slices", "item_slices", "notes",
    }
    assert "latency" not in path.read_text(encoding="utf-8")
    assert (log["n_users"], log["n_target_pairs"], log["seed"]) == (2, 3, 42)
    # user 1: 10 at rank 1, AP 1. user 2: 20 at rank 2 of [10, 20, 40], AP (1/2)/2
    assert log["overall"]["map@12"] == pytest.approx(0.625)
    assert log["overall"]["recall@12"] == pytest.approx(0.75)
    assert log["slices"]["is_cold_user"]["true"]["n"] == 1
    assert log["item_slices"]["is_cold_item"]["true"]["recall@12"] == 0.0


def test_dev_and_full_runs_are_kept_apart(tmp_path, monkeypatch):
    base = ["--baseline", "recent"]
    dev = main(base, data=EvalData(), runs_dir=tmp_path)
    full = main([*base, "--variant", "full"], data=EvalData(), runs_dir=tmp_path)
    assert dev == tmp_path / "dev" / "val" / "recent.json"
    assert full == tmp_path / "full" / "val" / "recent.json"
    assert (read(dev)["data_variant"], read(full)["data_variant"]) == ("dev", "full")

    monkeypatch.setenv("RECSYS_DATA", "full")
    data = EvalData()
    assert main(base, data=data, runs_dir=tmp_path) == full
    assert {call[2] for call in data.calls} == {"full"}


def test_invalid_recsys_data_is_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RECSYS_DATA", "prod")
    data = EvalData()
    with pytest.raises(SystemExit):
        main(["--baseline", "recent", "--variant", "dev"], data=data, runs_dir=tmp_path)
    assert "RECSYS_DATA" in capsys.readouterr().err
    assert data.calls == []


def test_prediction_file_run(tmp_path, capsys):
    table = rows((1, 99, 2), (1, 10, 1))
    path = main(
        ["--preds-path", "cands.parquet", "--model-name", "two_tower", "--stage", "retrieval"],
        data=EvalData(),
        read_table=lambda _: table,
        runs_dir=tmp_path,
    )
    log = read(path)
    assert path.name == "two_tower.json"
    assert log["overall"]["map@12"] == pytest.approx(0.5)  # user 2 has no rows and scores 0
    assert {"recall@12", "recall@100", "recall@500"} <= set(log["overall"])
    assert "recall@100" in log["slices"]["activity_bucket"]["1-4"]
    assert "hits@500" in log["item_slices"]["is_cold_item"]["false"]
    assert any("1 of 2 target users" in note for note in log["notes"])
    assert "warning" in capsys.readouterr().err


def test_bad_prediction_file_writes_nothing(tmp_path):
    with pytest.raises(SystemExit):
        main(["--preds", "p.parquet", "--model", "m"], data=EvalData(),
             read_table=lambda _: rows((1, 10, 0)), runs_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_pop_weeks_is_part_of_the_default_name(tmp_path):
    class Data(EvalData):
        def load_history(self, split, variant=None, history_weeks="config"):
            return history((1, 10, 1))

        def get_cutoff(self, split):
            return CUTOFF

    path = main(["--baseline", "popularity_1w", "--pop-weeks", "2"], data=Data(), runs_dir=tmp_path)
    assert path.name == "popularity_last2w.json"
    assert "pop_weeks: 2" in read(path)["notes"]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--baseline", "recent", "--preds", "p.parquet"],
        ["--preds", "p.parquet"],
        ["--baseline", "recent", "--stage", "retrieval"],
        ["--baseline", "recent", "--k", "100"],
        ["--baseline", "recent", "--k", "0"],
        ["--baseline", "popularity_26w", "--pop-weeks", "2"],
        ["--preds", "p.parquet", "--model", "m", "--pop-weeks", "2"],
        ["--preds", "p.parquet", "--model", "../m"],
        ["--split", "ranker_train", "--baseline", "recent"],
    ],
)
def test_bad_flag_combinations(argv, tmp_path):
    data = EvalData()
    with pytest.raises(SystemExit) as stop:
        main(argv, data=data, runs_dir=tmp_path)
    assert stop.value.code == 2
    assert data.calls == []


# ---------- tables and figure ----------


def make_runs(runs_dir, variant="full"):
    """Run logs written by evaluate itself, so they have its exact schema."""
    for baseline in ("recent", "popularity_1w"):
        main(["--variant", variant, "--baseline", baseline], data=EvalData(), runs_dir=runs_dir)


def plot(tmp_path, *extra):
    return plots_main(["--runs-dir", str(tmp_path / "runs"), "--report-dir", str(tmp_path / "report"), *extra])


def test_plots_full_outputs(tmp_path):
    make_runs(tmp_path / "runs")
    tex, md, png = plot(tmp_path, "--variant", "full")
    assert [p.relative_to(tmp_path / "report").as_posix() for p in (tex, md, png)] == [
        "tables/eval_results.tex",
        "tables/eval_results.md",
        "figures/eval_cold_start.png",
    ]
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    text = tex.read_text(encoding="utf-8")
    assert r"\label{tab:eval_results}" in text
    assert r"popularity\_1w & val & 0.62500" in text
    assert text.index(r"popularity\_1w") < text.index("recent &")
    assert "| popularity_1w | val | rerank | 2 | 0.62500 |" in md.read_text(encoding="utf-8")


def test_plots_never_show_latency(tmp_path):
    make_runs(tmp_path / "runs")
    log = tmp_path / "runs" / "full" / "val" / "recent.json"
    record = read(log)
    record["latency_p95_ms"] = record["overall"]["latency_p95_ms"] = 12.0
    log.write_text(json.dumps(record), encoding="utf-8")
    tex, md, _ = plot(tmp_path)
    for path in (tex, md):
        assert "latency" not in path.read_text(encoding="utf-8").lower()


def test_plots_dev_does_not_overwrite_full(tmp_path):
    make_runs(tmp_path / "runs", "full")
    make_runs(tmp_path / "runs", "dev")
    full = plot(tmp_path, "--variant", "full")
    before = [p.read_bytes() for p in full]
    dev = plot(tmp_path, "--variant", "dev")
    assert [p.name for p in dev] == ["eval_results_dev.tex", "eval_results_dev.md", "eval_cold_start_dev.png"]
    assert [p.read_bytes() for p in full] == before
    assert "DEV SAMPLE" in dev[0].read_text(encoding="utf-8")


def test_plots_read_val_and_test(tmp_path):
    runs = tmp_path / "runs"
    make_runs(runs)
    main(["--variant", "full", "--split", "test", "--confirm-test", "--baseline", "recent"],
         data=EvalData(), runs_dir=runs)
    assert "recent & test" in plot(tmp_path)[0].read_text(encoding="utf-8")
    only_val = plot(tmp_path, "--split", "val")[0].read_text(encoding="utf-8")
    assert "recent & val" in only_val and "& test" not in only_val


@pytest.mark.parametrize("make_folder", [False, True], ids=["missing", "empty"])
def test_plots_without_runs_fail_loudly(make_folder, tmp_path, capsys):
    if make_folder:
        (tmp_path / "runs" / "full" / "val").mkdir(parents=True)
    with pytest.raises(SystemExit) as stop:
        plot(tmp_path)
    assert stop.value.code == 2
    assert "no run logs" in capsys.readouterr().err
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize(
    "change, message",
    [({"n_users": 3}, "differ in n_users"), ({"data_variant": "dev"}, "holds a dev/val run")],
)
def test_plots_reject_runs_that_do_not_belong_together(change, message, tmp_path, capsys):
    make_runs(tmp_path / "runs")
    log = tmp_path / "runs" / "full" / "val" / "recent.json"
    log.write_text(json.dumps({**read(log), **change}), encoding="utf-8")
    with pytest.raises(SystemExit):
        plot(tmp_path)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "report").exists()
