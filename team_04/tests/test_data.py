"""End-to-end tests of the data pipeline on a small synthetic H&M-shaped dataset.

Run: python -m pytest -q tests/test_data.py   (takes a few seconds, no real data needed)
Every check is compared against a brute-force answer computed in plain Python.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import random
from datetime import date, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.data import api
from src.data.build import run
from src.data.config import load_config

CUTOFFS = {"ranker_train": date(2020, 9, 2), "val": date(2020, 9, 9), "test": date(2020, 9, 16)}
N_CUST, N_ART = 60, 30
START, END = date(2020, 6, 1), date(2020, 9, 22)

ART_COLS = [
    "article_id", "product_code", "prod_name", "product_type_no", "product_type_name", "product_group_name",
    "graphical_appearance_no", "graphical_appearance_name", "colour_group_code", "colour_group_name",
    "perceived_colour_value_id", "perceived_colour_value_name", "perceived_colour_master_id",
    "perceived_colour_master_name", "department_no", "department_name", "index_code", "index_name",
    "index_group_no", "index_group_name", "section_no", "section_name", "garment_group_no",
    "garment_group_name", "detail_desc",
]


def cid(i: int) -> str:
    return hashlib.sha256(f"c{i}".encode()).hexdigest()


def aid(j: int) -> str:
    return f"{108775000 + j:010d}"  # '0108775000' ... leading zero like the real data


NEW_ART = N_ART - 1      # first sold inside the val week -> cold item for val
OLD_ART = N_ART - 2      # sold long ago + in the val week -> cold only inside the 4-week window
COLD_CUST = N_CUST - 5   # first purchase inside the val week -> cold user for val
OLD_CUST = N_CUST - 4    # bought long ago + in the val week -> cold only inside the window


def make_raw(raw_dir) -> list[tuple]:
    rng = random.Random(0)
    raw_dir.mkdir(parents=True, exist_ok=True)

    with open(raw_dir / "customers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency", "age", "postal_code"])
        for i in range(N_CUST):
            w.writerow([cid(i), rng.choice(["1.0", ""]), rng.choice(["1.0", ""]),
                        rng.choice(["ACTIVE", "PRE-CREATE", ""]), rng.choice(["NONE", "None", "Regularly", ""]),
                        rng.choice(["", str(rng.randint(16, 80))]), f"p{i % 7}"])

    with open(raw_dir / "articles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ART_COLS)
        for j in range(N_ART):
            row = {c: str(rng.randint(-1, 4)) for c in ART_COLS}
            row.update(article_id=aid(j), product_group_name=rng.choice(["Garment Upper body", "Shoes"]),
                       index_code=rng.choice("ABCD"), detail_desc="a, quoted, description")
            w.writerow([row[c] for c in ART_COLS])

    rows = []
    d = START
    while d <= END:
        for _ in range(rng.randint(3, 8)):
            i = rng.randrange(N_CUST - 10)  # customers 50..59 have no random history
            j = rng.randrange(N_ART - 2)  # NEW_ART and OLD_ART only appear in the planted rows
            rows.append((d, cid(i), aid(j), round(rng.random() / 10, 6), rng.choice([1, 2])))
        d += timedelta(days=1)
    rows += [
        (date(2020, 9, 10), cid(COLD_CUST), aid(0), 0.03, 2),
        (date(2020, 9, 10), cid(1), aid(2), 0.02, 2),   # 2 units of the same item -> one target pair
        (date(2020, 9, 10), cid(1), aid(2), 0.02, 2),
        (date(2020, 9, 11), cid(3), aid(NEW_ART), 0.05, 1),
        (date(2020, 9, 17), cid(4), aid(NEW_ART), 0.05, 1),
        (date(2020, 6, 15), cid(OLD_CUST), aid(OLD_ART), 0.04, 1),
        (date(2020, 9, 12), cid(OLD_CUST), aid(OLD_ART), 0.04, 1),
    ]
    rows.sort(key=lambda r: r[0])  # like the real file: ordered by date
    with open(raw_dir / "transactions_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
        for r in rows:
            w.writerow([r[0].isoformat(), *r[1:]])
    return rows


def make_cfg(tmp, name="out") -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["paths"] = {"raw": str(tmp / "raw"), "out_full": str(tmp / name), "out_dev": str(tmp / name / "dev")}
    cfg["splits"] = dict(CUTOFFS)
    cfg["feature_cutoffs"] = {"serve": date(2020, 9, 23)}
    cfg.update(dev_sample_every=2, history_weeks=4, seq_len=5)
    return cfg


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hm")
    rows = make_raw(tmp / "raw")
    cfg = make_cfg(tmp)
    run(cfg, "full")
    run(cfg, "dev")
    cmap, amap = api.load_maps("full", cfg)
    c_idx = dict(zip(cmap["customer_id"], cmap["customer_idx"]))
    a_idx = dict(zip(amap["article_id"], amap["article_idx"]))
    tx = [(t, c_idx[c], a_idx[a], k) for k, (t, c, a, _, _) in enumerate(rows)]  # k = file order
    return tmp, cfg, rows, tx, c_idx, a_idx


def test_id_maps(built):
    _, cfg, rows, _, c_idx, a_idx = built
    cmap, amap = api.load_maps("full", cfg)
    assert "0108775015" in set(amap["article_id"])                       # leading zero kept
    assert sorted(amap["article_idx"]) == list(range(1, N_ART + 1))       # contiguous, 0 reserved
    assert sorted(cmap["customer_idx"]) == list(range(1, N_CUST + 1))
    assert cmap["customer_id"].n_unique() == cmap.height
    vocab = api.load_vocab("full", cfg)
    assert vocab["article_idx"] == N_ART + 1 and vocab["customer_idx"] == N_CUST + 1


def test_transactions_complete(built):
    _, cfg, rows, tx, _, _ = built
    df = api.load_transactions("full", cfg, lazy=False).sort("tx_id")
    assert df.height == len(rows)
    assert df.null_count().sum_horizontal().item() == 0
    assert df["tx_id"].to_list() == list(range(len(rows)))
    got = list(zip(df["t_dat"], df["customer_idx"], df["article_idx"]))
    assert got == [(t, c, a) for t, c, a, _ in tx]


@pytest.mark.parametrize("split", list(CUTOFFS))
def test_history_has_no_leakage(built, split):
    _, cfg, _, tx, _, _ = built
    cutoff = CUTOFFS[split]
    h = api.load_history(split, "full", cfg)
    assert h["t_dat"].max() < cutoff
    assert h["t_dat"].min() >= cutoff - timedelta(weeks=4)
    expected = sum(1 for t, *_ in tx if cutoff - timedelta(weeks=4) <= t < cutoff)
    assert h.height == expected
    assert api.load_history(split, "full", cfg, history_weeks=None).height == sum(1 for t, *_ in tx if t < cutoff)


@pytest.mark.parametrize("split", list(CUTOFFS))
def test_targets_match_bruteforce(built, split):
    _, cfg, _, tx, _, _ = built
    cutoff = CUTOFFS[split]
    end = cutoff + timedelta(days=7)
    want = {}
    for t, c, a, _ in tx:
        if cutoff <= t < end:
            want.setdefault(c, set()).add(a)
    tg = api.load_targets(split, "full", cfg)
    got = {c: set(arts) for c, arts in zip(tg["customer_idx"].to_list(), tg["articles"].to_list())}
    assert got == want
    hist_n = {}
    for t, c, *_ in tx:
        if t < cutoff:
            hist_n[c] = hist_n.get(c, 0) + 1
    labels = {0: "0", 1: "1-4", 5: "5-19", 20: "20+"}
    for r in tg.iter_rows(named=True):
        n = hist_n.get(r["customer_idx"], 0)
        assert r["n_hist_purchases"] == n and r["is_cold_user"] == (n == 0)
        assert r["activity_bucket"] == labels[max(k for k in labels if k <= n)]
    pairs = api.load_target_pairs(split, "full", cfg)
    assert pairs.height == sum(len(s) for s in want.values())


def test_cold_flags(built):
    _, cfg, _, _, c_idx, a_idx = built
    val = api.load_targets("val", "full", cfg)
    row = val.filter(pl.col("customer_idx") == c_idx[cid(COLD_CUST)])
    assert row["is_cold_user"].item() is True and row["activity_bucket"].item() == "0"
    dup = val.filter(pl.col("customer_idx") == c_idx[cid(1)])["articles"].to_list()[0]
    assert dup.count(a_idx[aid(2)]) == 1                                   # 2 units -> 1 pair
    vp = api.load_target_pairs("val", "full", cfg).filter(pl.col("article_idx") == a_idx[aid(NEW_ART)])
    assert vp["is_cold_item"].all()                                        # new in val week
    tp = api.load_target_pairs("test", "full", cfg).filter(pl.col("article_idx") == a_idx[aid(NEW_ART)])
    assert tp.height == 1 and not tp["is_cold_item"].any()                 # seen before test week
    it = api.load_item_features("val", "full", cfg).filter(pl.col("article_idx") == a_idx[aid(NEW_ART)])
    assert it["is_cold_item"].item() is True and it["days_since_first_sale"].item() == -1


def test_window_cold_flags(built):
    _, cfg, _, _, c_idx, a_idx = built
    row = api.load_targets("val", "full", cfg).filter(pl.col("customer_idx") == c_idx[cid(OLD_CUST)]).row(0, named=True)
    assert row["is_cold_user"] is False and row["is_cold_user_window"] is True
    assert row["n_hist_purchases"] == 1 and row["n_hist_purchases_window"] == 0
    p = api.load_target_pairs("val", "full", cfg).filter(pl.col("article_idx") == a_idx[aid(OLD_ART)]).row(0, named=True)
    assert p["is_cold_item"] is False and p["is_cold_item_window"] is True
    # the cold-user customer from the val week is cold under both definitions
    row = api.load_targets("val", "full", cfg).filter(pl.col("customer_idx") == c_idx[cid(COLD_CUST)]).row(0, named=True)
    assert row["is_cold_user"] and row["is_cold_user_window"]


@pytest.mark.parametrize("split", ["val", "test", "serve"])
def test_sequences_match_bruteforce(built, split):
    _, cfg, _, tx, _, _ = built
    cutoff = {**CUTOFFS, "serve": date(2020, 9, 23)}[split]
    first = {}
    for t, c, a, k in tx:
        if t < cutoff and (c, t, a) not in first:
            first[(c, t, a)] = k
    per_user = {}
    for (c, t, a), k in sorted(first.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[1])):
        per_user.setdefault(c, []).append(a)
    seqs = api.load_user_sequences(split, "full", cfg)
    got = dict(zip(seqs["customer_idx"].to_list(), seqs["seq"].to_list()))
    assert got == {c: s[-5:] for c, s in per_user.items()}


@pytest.mark.parametrize("split", ["val", "test", "serve"])
def test_features_match_bruteforce(built, split):
    """Every item and user, every count column. Transactions exist on every cutoff
    day, so a `<=` instead of `<` leak changes counts and makes days_since_* == 0."""
    _, cfg, _, tx, _, _ = built
    cutoff = {**CUTOFFS, "serve": date(2020, 9, 23)}[split]
    before = [(t, c, a) for t, c, a, _ in tx if t < cutoff]
    hs = cutoff - timedelta(weeks=4)

    items = api.load_item_features(split, "full", cfg)
    assert items.height == N_ART
    for r in items.iter_rows(named=True):
        a = r["article_idx"]
        rows = [(t, c) for t, c, x in before if x == a]
        assert r["sales_1w"] == sum(t >= cutoff - timedelta(7) for t, _ in rows)
        assert r["sales_4w"] == sum(t >= cutoff - timedelta(28) for t, _ in rows)
        assert r["sales_hist"] == sum(t >= hs for t, _ in rows)
        assert r["buyers_4w"] == len({c for t, c in rows if t >= cutoff - timedelta(28)})
        assert r["is_cold_item"] == (not rows)
        if rows:
            assert r["days_since_last_sale"] == (cutoff - max(t for t, _ in rows)).days >= 1
            assert r["days_since_first_sale"] == (cutoff - min(t for t, _ in rows)).days
        else:
            assert r["days_since_last_sale"] == r["days_since_first_sale"] == -1

    users = api.load_user_features(split, "full", cfg)
    assert users.height == N_CUST
    for r in users.iter_rows(named=True):
        rows = [(t, a) for t, c, a in before if c == r["customer_idx"]]
        assert r["n_purchases"] == len(rows)
        assert r["n_purchases_4w"] == sum(t >= cutoff - timedelta(28) for t, _ in rows)
        assert r["n_distinct_articles"] == len({a for _, a in rows})
        assert r["is_cold_user"] == (not rows)
        if rows:
            assert r["days_since_last_purchase"] == (cutoff - max(t for t, _ in rows)).days >= 1
        else:
            assert r["days_since_last_purchase"] == -1


def test_codes_reserve_zero(built):
    _, cfg, *_ = built
    vocab = api.load_vocab("full", cfg)
    for df in (api.load_item_features("val", "full", cfg), api.load_user_features("val", "full", cfg)):
        for col in [c for c in df.columns if c.endswith("_code") and c in vocab]:
            # synthetic data has no missing categories -> every code is 1..vocab-1, max used
            assert df[col].min() >= 1, col
            assert df[col].max() == vocab[col] - 1, col


def test_dev_sample_is_deterministic(built, tmp_path):
    tmp, cfg, *_ = built
    dev = api.load_transactions("dev", cfg, lazy=False).sort("tx_id")
    assert dev.height > 0 and (dev["customer_idx"] % 2 == 0).all()
    cfg2 = make_cfg(tmp, name="out_again")
    run(cfg2, "dev")
    assert_frame_equal(dev, api.load_transactions("dev", cfg2, lazy=False).sort("tx_id"))
    assert_frame_equal(api.load_targets("val", "dev", cfg), api.load_targets("val", "dev", cfg2))
    # dev and full share the same ID maps
    assert_frame_equal(api.load_maps("dev", cfg)[1], api.load_maps("full", cfg)[1])
    # dev user features only cover the sampled customers
    users = api.load_user_features("val", "dev", cfg)
    assert users.height == N_CUST // 2 and (users["customer_idx"] % 2 == 0).all()


def test_check_fit(built):
    _, cfg, *_ = built
    api.check_fit("ranker_train", "ranker_train", cfg)
    api.check_fit("val", "test", cfg)
    with pytest.raises(ValueError):
        api.check_fit("val", "ranker_train", cfg)
    api.check_fit("val", "test", cfg, strict=True)
    with pytest.raises(ValueError):
        api.check_fit("val", "val", cfg, strict=True)


def test_pad_sequences():
    out = api.pad_sequences([[1, 2, 3], [], None, list(range(1, 9))], seq_len=5)
    assert out.tolist() == [[0, 0, 1, 2, 3], [0] * 5, [0] * 5, [4, 5, 6, 7, 8]]
