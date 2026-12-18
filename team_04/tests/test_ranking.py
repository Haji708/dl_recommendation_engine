"""Unit and brute-force integration tests for the Ranking module foundation.

Run: python -m pytest -q tests/test_ranking.py   (takes a few seconds, no real data needed)
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.data import api
from src.data.build import run as build_data
from src.ranking import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    ID_COLS,
    LABEL_COL,
    NUMERICAL_COLS,
    RankingPaths,
    attach_labels,
    build_ranking_frame,
    categorical_cardinalities,
    check_reranker_splits,
    export_predictions,
    generate_fallback_candidates,
    load_candidates,
    load_config,
    normalize_candidates,
    prepare_training_frame,
    query_group_sizes,
    rank_predictions,
)
from tests.test_data import COLD_CUST, CUTOFFS, NEW_ART, aid, cid, make_cfg, make_raw


@pytest.fixture(scope="module")
def synthetic_env(tmp_path_factory):
    """Build synthetic full + dev H&M datasets matching test_data.py."""
    tmp = tmp_path_factory.mktemp("hm_rank")
    rows = make_raw(tmp / "raw")
    data_cfg = make_cfg(tmp)
    build_data(data_cfg, "full")
    build_data(data_cfg, "dev")
    cmap, amap = api.load_maps("full", data_cfg)
    c_idx = dict(zip(cmap["customer_id"], cmap["customer_idx"]))
    a_idx = dict(zip(amap["article_id"], amap["article_idx"]))
    tx = [(t, c_idx[c], a_idx[a], price) for (t, c, a, price, _) in rows]
    return tmp, data_cfg, tx, c_idx, a_idx


# ---------- config & protocol guard ----------

def test_ranking_config_and_paths():
    cfg = load_config()
    assert cfg["protocol"]["top_k_output"] == 12
    assert cfg["protocol"]["train_split"] == "ranker_train"
    assert cfg["protocol"]["eval_split"] == "val"
    p_full = RankingPaths(cfg, "full")
    p_dev = RankingPaths(cfg, "dev")
    assert p_full.variant == "full" and p_dev.variant == "dev"
    assert p_full.prediction_file("val", "lightgbm").name == "lightgbm_val.parquet"
    assert p_dev.candidate_file("val", "fallback").name == "fallback_val.parquet"
    with pytest.raises(ValueError):
        RankingPaths(cfg, "invalid")


def test_reranker_protocol_guard(synthetic_env):
    _, data_cfg, *_ = synthetic_env
    check_reranker_splits("ranker_train", "val", data_cfg)
    check_reranker_splits("val", "test", data_cfg)
    check_reranker_splits("val", "serve", data_cfg)
    for bad_train, bad_eval in [("val", "val"), ("val", "ranker_train"), ("test", "val")]:
        with pytest.raises(ValueError):
            check_reranker_splits(bad_train, bad_eval, data_cfg)


# ---------- candidate I/O & normalization ----------

def test_normalize_candidates_dedupe_padding_and_scores(tmp_path):
    raw = pl.DataFrame(
        {
            "customer_idx": [0, 1, 1, 1, 1, 2, 2],
            "article_idx": [5, 0, 10, 10, 20, 30, 40],
            "rank": [1, 1, 3, 2, 5, 1, 2],
            "score": [0.9, 0.8, 0.2, 0.7, float("nan"), 0.5, float("inf")],
        }
    )
    norm = normalize_candidates(raw)
    assert norm.columns == ["customer_idx", "article_idx", "retrieval_rank", "retrieval_score"]
    assert norm.schema == {
        "customer_idx": pl.Int32,
        "article_idx": pl.Int32,
        "retrieval_rank": pl.Int32,
        "retrieval_score": pl.Float32,
    }
    # Padding dropped, repeated (1, 10) keeps best rank=2, dense re-ranking 1..K.
    assert norm.select("customer_idx", "article_idx", "retrieval_rank").to_dicts() == [
        {"customer_idx": 1, "article_idx": 10, "retrieval_rank": 1},
        {"customer_idx": 1, "article_idx": 20, "retrieval_rank": 2},
        {"customer_idx": 2, "article_idx": 30, "retrieval_rank": 1},
        {"customer_idx": 2, "article_idx": 40, "retrieval_rank": 2},
    ]
    # Non-finite scores replaced cleanly with finite values.
    scores = norm["retrieval_score"].to_numpy()
    assert np.isfinite(scores).all()

    # Truncation + Parquet round-trip.
    p = tmp_path / "cands.parquet"
    raw.write_parquet(p)
    top1 = load_candidates(p, max_candidates=1)
    assert top1.height == 2
    assert top1["retrieval_rank"].to_list() == [1, 1]


def test_normalize_candidates_without_score_column():
    raw = pl.DataFrame({"customer_idx": [5, 5], "article_idx": [9, 3], "rank": [2, 1]})
    norm = normalize_candidates(raw)
    assert norm["article_idx"].to_list() == [3, 9]
    assert norm["retrieval_rank"].to_list() == [1, 2]
    assert norm["retrieval_score"][0] > norm["retrieval_score"][1]


def test_normalize_candidates_rejects_invalid_inputs():
    # Rank tie within the same user
    tied = pl.DataFrame({"customer_idx": [1, 1], "article_idx": [2, 3], "rank": [1, 1]})
    with pytest.raises(ValueError, match="duplicate candidate rank"):
        normalize_candidates(tied)

    # Rank < 1
    bad_rank = pl.DataFrame({"customer_idx": [1], "article_idx": [2], "rank": [0]})
    with pytest.raises(ValueError, match="rank must be >= 1"):
        normalize_candidates(bad_rank)

    # Negative customer_idx
    neg_id = pl.DataFrame({"customer_idx": [-1], "article_idx": [2], "rank": [1]})
    with pytest.raises(ValueError, match="IDs must be >= 0"):
        normalize_candidates(neg_id)

    # Missing required column
    with pytest.raises(ValueError, match="missing required columns"):
        normalize_candidates(pl.DataFrame({"customer_idx": [1], "article_idx": [2]}))

    # Null integer ID
    null_id = pl.DataFrame({"customer_idx": [1, None], "article_idx": [2, 3], "rank": [1, 2]})
    with pytest.raises(ValueError, match="non-null integers"):
        normalize_candidates(null_id)


# ---------- prediction export contract ----------

def test_export_predictions_matches_evaluation_contract(tmp_path):
    df = pl.DataFrame(
        {
            "customer_idx": [0, 1, 1, 1, 1, 1, 1, 2, 2],
            "article_idx": [7, 0, 10, 5, 5, 8, 9, 1, 2],
            "score": [
                9.0,           # padding customer -> dropped
                9.0,           # padding article -> dropped
                float("nan"),  # NaN -> dropped (must NOT rank first!)
                0.5,           # duplicate (1, 5) lower score
                0.8,           # duplicate (1, 5) higher score -> kept
                0.8,           # tie with article 5 -> article 5 wins (smaller article_idx)
                0.3,           # rank 3 for user 1
                float("inf"),  # +inf -> excluded
                0.25,          # rank 1 for user 2
            ],
        }
    )
    out_path = tmp_path / "preds_val.parquet"
    ranked = export_predictions(df, out_path, top_k=2)

    assert out_path.exists()
    loaded = pl.read_parquet(out_path)
    assert_frame_equal(ranked, loaded)
    assert loaded.schema == {
        "customer_idx": pl.Int32,
        "article_idx": pl.Int32,
        "rank": pl.Int32,
        "score": pl.Float32,
    }
    assert loaded.select("customer_idx", "article_idx", "rank").to_dicts() == [
        {"customer_idx": 1, "article_idx": 5, "rank": 1},
        {"customer_idx": 1, "article_idx": 8, "rank": 2},
        {"customer_idx": 2, "article_idx": 2, "rank": 1},
    ]
    assert np.isfinite(loaded["score"].to_numpy()).all()

    with pytest.raises(ValueError, match="negative id"):
        rank_predictions(pl.DataFrame({"customer_idx": [-1], "article_idx": [2], "score": [0.5]}))


# ---------- fallback candidate generator ----------

def test_fallback_candidates_no_leakage_and_cold_user_coverage(synthetic_env, tmp_path):
    _, data_cfg, _, c_idx, a_idx = synthetic_env
    cold_u = c_idx[cid(COLD_CUST)]
    new_art = a_idx[aid(NEW_ART)]

    out_file = tmp_path / "fallback_val.parquet"
    cands = generate_fallback_candidates(
        "val", variant="full", data_cfg=data_cfg, top_k=15, out_path=out_file
    )
    assert out_file.exists()
    assert cands.columns == ["customer_idx", "article_idx", "rank", "score"]

    # Every evaluation user in val receives candidates, including the cold user.
    val_users = set(api.load_targets("val", "full", data_cfg)["customer_idx"].to_list())
    assert set(cands["customer_idx"].to_list()) == val_users
    cold_cands = cands.filter(pl.col("customer_idx") == cold_u)
    assert cold_cands.height == 15
    assert cold_cands["rank"].to_list() == list(range(1, 16))

    # Zero leakage: NEW_ART was first sold during the val week, so it cannot be in val candidates.
    assert new_art not in set(cands["article_idx"].to_list())

    # Warm user's most recent pre-cutoff item appears in their candidate set.
    seqs = api.load_user_sequences("val", "full", data_cfg)
    warm_rows = seqs.join(
        pl.DataFrame({"customer_idx": list(val_users)}, schema={"customer_idx": pl.Int32}),
        on="customer_idx",
        how="semi",
    )
    assert warm_rows.height > 0
    u0 = warm_rows["customer_idx"][0]
    most_recent_item = warm_rows["seq"][0][-1]
    u0_top_items = cands.filter(pl.col("customer_idx") == u0)["article_idx"].to_list()
    assert most_recent_item in u0_top_items

    # Deterministic on repeated calls and valid via load_candidates.
    cands_again = generate_fallback_candidates("val", variant="full", data_cfg=data_cfg, top_k=15)
    assert_frame_equal(cands, cands_again)
    norm = load_candidates(out_file)
    assert norm.height == cands.height

    # Feature-only split 'serve' requires explicit users.
    with pytest.raises(ValueError, match="no target table"):
        generate_fallback_candidates("serve", variant="full", data_cfg=data_cfg, top_k=10)
    serve_cands = generate_fallback_candidates(
        "serve", users=[cold_u, u0], variant="full", data_cfg=data_cfg, top_k=10
    )
    assert set(serve_cands["customer_idx"].to_list()) == {cold_u, u0}


# ---------- feature engineering: brute-force & edge-case verification ----------

@pytest.mark.parametrize("split", ["ranker_train", "val", "test"])
def test_ranking_features_match_bruteforce_no_leakage(synthetic_env, split):
    _, data_cfg, tx, c_idx, a_idx = synthetic_env
    cutoff = CUTOFFS[split]
    hs = cutoff - timedelta(weeks=data_cfg["history_weeks"])
    w4 = cutoff - timedelta(days=28)

    cands = generate_fallback_candidates(split, variant="full", data_cfg=data_cfg, top_k=12)
    frame = build_ranking_frame(cands, split=split, variant="full", data_cfg=data_cfg)

    assert frame.columns == list(ID_COLS) + list(CATEGORICAL_COLS) + list(NUMERICAL_COLS)
    assert frame.height == cands.height
    assert frame.null_count().sum_horizontal().item() == 0

    for col in CATEGORICAL_COLS:
        assert frame.schema[col] == pl.Int32
    for col in NUMERICAL_COLS:
        assert frame.schema[col] == pl.Float32
        assert np.isfinite(frame[col].to_numpy()).all(), f"non-finite values in {col}"

    # Verify categorical cardinalities cover all observed codes.
    vocab = api.load_vocab("full", data_cfg)
    cards = categorical_cardinalities(vocab)
    assert set(cards) == set(CATEGORICAL_COLS)
    for col, size in cards.items():
        assert frame[col].min() >= 0 and frame[col].max() < size, f"code out of range for {col}"

    # Brute-force reference computed directly from raw transactions strictly < cutoff.
    hist_tx = [(t, u, a) for (t, u, a, _) in tx if hs <= t < cutoff]
    items_df = api.load_item_features(split, "full", data_cfg)
    item_meta = {r["article_idx"]: r for r in items_df.iter_rows(named=True)}
    users_df = api.load_user_features(split, "full", data_cfg)
    user_meta = {r["customer_idx"]: r for r in users_df.iter_rows(named=True)}

    by_user_tx: dict[int, list[tuple[date, int]]] = {}
    for t, u, a in hist_tx:
        by_user_tx.setdefault(u, []).append((t, a))

    for row in frame.iter_rows(named=True):
        u = row["customer_idx"]
        a = row["article_idx"]
        u_tx = by_user_tx.get(u, [])
        u_n = len(u_tx)
        item_dates = [t for (t, art) in u_tx if art == a]

        assert row["user_item_purchase_count"] == pytest.approx(float(len(item_dates)))
        assert row["user_item_purchase_count_4w"] == pytest.approx(
            float(sum(t >= w4 for t in item_dates))
        )
        assert row["user_bought_item_before"] == pytest.approx(1.0 if item_dates else 0.0)
        if item_dates:
            expected_days = float((cutoff - max(item_dates)).days)
            assert expected_days >= 1.0  # proves strict < cutoff (no same-day leakage)
            assert row["days_since_user_bought_item"] == pytest.approx(expected_days)
        else:
            assert row["days_since_user_bought_item"] == pytest.approx(-1.0)

        # Taxonomy affinities (ignoring code 0).
        for cat_col, prefix in (
            ("product_type_no_code", "user_product_type"),
            ("department_no_code", "user_dept"),
            ("colour_group_code_code", "user_colour"),
            ("garment_group_no_code", "user_garment_group"),
        ):
            target_code = item_meta[a][cat_col]
            if target_code == 0:
                exp_cnt = 0.0
            else:
                exp_cnt = float(sum(item_meta[art][cat_col] == target_code for _, art in u_tx))
            exp_ratio = exp_cnt / u_n if u_n > 0 else 0.0
            assert row[f"{prefix}_count"] == pytest.approx(exp_cnt)
            assert row[f"{prefix}_ratio"] == pytest.approx(exp_ratio, abs=1e-5)

        # Favourite index group match & price comparison neutrality for cold users.
        u_info = user_meta[u]
        i_info = item_meta[a]
        fav_group = u_info["fav_index_group_no_code"]
        is_fav_match = fav_group > 0 and fav_group == i_info["index_group_no_code"]
        assert row["matches_fav_index_group"] == pytest.approx(1.0 if is_fav_match else 0.0)

        if u_info["is_cold_user"] or u_info["mean_price"] <= 0.0:
            assert row["price_diff"] == pytest.approx(0.0)
            assert row["price_ratio"] == pytest.approx(1.0)
        else:
            assert row["price_diff"] == pytest.approx(
                i_info["mean_price"] - u_info["mean_price"], abs=1e-5
            )
            assert row["price_ratio"] == pytest.approx(
                i_info["mean_price"] / (u_info["mean_price"] + 1e-5), rel=1e-4
            )


def test_ranking_features_all_cold_users_and_single_candidate(synthetic_env):
    _, data_cfg, _, c_idx, a_idx = synthetic_env
    cold_u = c_idx[cid(COLD_CUST)]
    art0 = a_idx[aid(0)]

    # Single candidate for a cold user -> empty history join + zero std in retrieval score.
    cands = pl.DataFrame(
        {"customer_idx": [cold_u], "article_idx": [art0], "rank": [1], "score": [0.42]}
    )
    frame = build_ranking_frame(cands, split="val", variant="full", data_cfg=data_cfg)
    assert frame.height == 1
    assert frame["is_cold_user"].item() == pytest.approx(1.0)
    assert frame["retrieval_score_z"].item() == pytest.approx(0.0)
    assert frame["retrieval_score_diff_max"].item() == pytest.approx(0.0)
    assert frame["price_diff"].item() == pytest.approx(0.0)
    assert frame["price_ratio"].item() == pytest.approx(1.0)
    assert frame["days_since_user_bought_item"].item() == pytest.approx(-1.0)
    assert frame["is_cold_user_and_popular_item"].item() == pytest.approx(
        math.log1p(frame["sales_1w"].item()), rel=1e-5
    )


def test_ranking_features_work_on_serve_and_dev_variant(synthetic_env):
    _, data_cfg, _, c_idx, _ = synthetic_env
    dev_cands = generate_fallback_candidates("val", variant="dev", data_cfg=data_cfg, top_k=10)
    dev_frame = build_ranking_frame(dev_cands, split="val", variant="dev", data_cfg=data_cfg)
    assert dev_frame.height == dev_cands.height
    assert dev_frame.null_count().sum_horizontal().item() == 0

    serve_users = [c_idx[cid(1)], c_idx[cid(COLD_CUST)]]
    serve_cands = generate_fallback_candidates(
        "serve", users=serve_users, variant="full", data_cfg=data_cfg, top_k=8
    )
    serve_frame = build_ranking_frame(serve_cands, split="serve", variant="full", data_cfg=data_cfg)
    assert serve_frame.height == serve_cands.height
    assert set(serve_frame["customer_idx"].to_list()) == set(serve_users)


# ---------- labels, training frame prep, and group sizes ----------

def test_attach_labels_prepare_training_frame_and_group_sizes(synthetic_env):
    _, data_cfg, *_ = synthetic_env
    cands = generate_fallback_candidates("ranker_train", variant="full", data_cfg=data_cfg, top_k=28)
    frame = build_ranking_frame(cands, split="ranker_train", variant="full", data_cfg=data_cfg)
    labeled = attach_labels(frame, split="ranker_train", variant="full", data_cfg=data_cfg)

    assert LABEL_COL in labeled.columns
    assert labeled.schema[LABEL_COL] == pl.Int8

    # Verify labels match ground-truth target pairs identically.
    gt_pairs = set(
        api.load_target_pairs("ranker_train", "full", data_cfg)
        .select("customer_idx", "article_idx")
        .iter_rows()
    )
    for u, a, y in labeled.select("customer_idx", "article_idx", LABEL_COL).iter_rows():
        assert y == (1 if (u, a) in gt_pairs else 0)

    # Zero-positive filtering and deterministic negative downsampling.
    train_df = prepare_training_frame(
        labeled, max_negatives_per_user=4, drop_zero_positive_groups=True, seed=123
    )
    train_df_again = prepare_training_frame(
        labeled, max_negatives_per_user=4, drop_zero_positive_groups=True, seed=123
    )
    assert_frame_equal(train_df, train_df_again)
    assert train_df.height > 0

    per_user = train_df.group_by("customer_idx").agg(
        (pl.col(LABEL_COL) == 1).sum().alias("n_pos"),
        (pl.col(LABEL_COL) == 0).sum().alias("n_neg"),
    )
    assert (per_user["n_pos"] >= 1).all()
    assert (per_user["n_neg"] <= 4).all()

    # All positives from retained users must be preserved intact.
    orig_pos = labeled.filter(pl.col(LABEL_COL) == 1)
    orig_pos = orig_pos.select("customer_idx", "article_idx").sort("customer_idx", "article_idx")
    kept_pos = train_df.filter(pl.col(LABEL_COL) == 1)
    kept_pos = kept_pos.select("customer_idx", "article_idx").sort("customer_idx", "article_idx")
    assert_frame_equal(orig_pos, kept_pos)

    # Contiguous query group sizes sum to total rows and match per-user counts.
    groups = query_group_sizes(train_df)
    assert int(groups.sum()) == train_df.height
    assert groups.size == train_df["customer_idx"].n_unique()

    # Non-contiguous customer_idx must raise ValueError.
    broken_order = pl.DataFrame({"customer_idx": [1, 2, 1], "article_idx": [10, 11, 12]})
    with pytest.raises(ValueError, match="not contiguously grouped"):
        query_group_sizes(broken_order)

    # Feature list consistency sanity check.
    assert len(FEATURE_COLS) == len(CATEGORICAL_COLS) + len(NUMERICAL_COLS)
    assert len(set(FEATURE_COLS)) == len(FEATURE_COLS)
