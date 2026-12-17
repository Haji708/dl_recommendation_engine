"""Unit and end-to-end tests for the LightGBM Stage-2 reranker.

Run: python -m pytest -q tests/test_lgbm_ranker.py
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.data import api
from src.data.build import run as build_data
from src.ranking import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    LABEL_COL,
    NUMERICAL_COLS,
    LightGBMReranker,
    attach_labels,
    build_ranking_frame,
    check_reranker_splits,
    export_predictions,
    generate_fallback_candidates,
    load_config,
    prepare_training_frame,
)
from tests.test_data import make_cfg, make_raw


@pytest.fixture(scope="module")
def synthetic_ranking_splits(tmp_path_factory):
    """Build synthetic H&M data plus train (ranker_train) and eval (val) ranking frames."""
    tmp = tmp_path_factory.mktemp("hm_lgbm")
    make_raw(tmp / "raw")
    data_cfg = make_cfg(tmp)
    build_data(data_cfg, "full")

    check_reranker_splits("ranker_train", "val", data_cfg)

    train_cands = generate_fallback_candidates(
        "ranker_train", variant="full", data_cfg=data_cfg, top_k=28
    )
    train_frame = build_ranking_frame(
        train_cands, split="ranker_train", variant="full", data_cfg=data_cfg
    )
    train_labeled = attach_labels(
        train_frame, split="ranker_train", variant="full", data_cfg=data_cfg
    )
    train_ready = prepare_training_frame(
        train_labeled, drop_zero_positive_groups=True, seed=42
    )

    val_cands = generate_fallback_candidates(
        "val", variant="full", data_cfg=data_cfg, top_k=20
    )
    val_frame = build_ranking_frame(
        val_cands, split="val", variant="full", data_cfg=data_cfg
    )
    val_labeled = attach_labels(
        val_frame, split="val", variant="full", data_cfg=data_cfg
    )
    val_targets = api.load_targets("val", "full", data_cfg)

    return data_cfg, train_ready, val_frame, val_labeled, val_targets


def _fast_params(objective: str) -> dict:
    return {
        "objective": objective,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 2,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "n_estimators": 20,
        "early_stopping_rounds": 5,
    }


def _make_clean_signal_frame(n_users: int, items_per_user: int, start_user: int = 1) -> pl.DataFrame:
    """Create a small dataset where positive rows have strong retrieval and repurchase signals."""
    rows: list[dict] = []
    for offset in range(n_users):
        user_id = start_user + offset
        for pos in range(items_per_user):
            is_pos = 1 if pos == 0 else 0
            row: dict = {
                "customer_idx": user_id,
                "article_idx": pos + 1,
                LABEL_COL: is_pos,
            }
            for col in CATEGORICAL_COLS:
                row[col] = 1
            for col in NUMERICAL_COLS:
                row[col] = 0.0
            row["retrieval_rank"] = float(pos + 1)
            row["retrieval_score"] = 5.0 if is_pos else float(items_per_user - pos) * 0.1
            row["user_item_purchase_count"] = 3.0 if is_pos else 0.0
            row["user_bought_item_before"] = 1.0 if is_pos else 0.0
            rows.append(row)

    frame = pl.DataFrame(rows)
    cast_exprs = [
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col(LABEL_COL).cast(pl.Int8),
    ]
    for col in CATEGORICAL_COLS:
        cast_exprs.append(pl.col(col).cast(pl.Int32))
    for col in NUMERICAL_COLS:
        cast_exprs.append(pl.col(col).cast(pl.Float32))
    return frame.with_columns(cast_exprs)


# ---------- config & error handling ----------

def test_from_config_and_validation_errors():
    cfg = load_config()
    ranker = LightGBMReranker.from_config(cfg)
    assert ranker.objective == "lambdarank"
    assert ranker.feature_cols == FEATURE_COLS

    binary_ranker = LightGBMReranker.from_config(cfg, objective="binary")
    assert binary_ranker.objective == "binary"

    with pytest.raises(ValueError, match="unsupported LightGBM objective"):
        LightGBMReranker(params={"objective": "regression"})

    with pytest.raises(RuntimeError, match="not fitted"):
        ranker.predict_scores(pl.DataFrame())
    with pytest.raises(RuntimeError, match="not fitted"):
        ranker.feature_importance()
    with pytest.raises(RuntimeError, match="not fitted"):
        ranker.save("/tmp/unused")

    with pytest.raises(ValueError, match="train_frame is empty"):
        ranker.fit(pl.DataFrame())


# ---------- end-to-end synthetic H&M training, inference & save/load ----------

@pytest.mark.parametrize("objective", ["lambdarank", "binary"])
def test_lgbm_end_to_end_train_predict_export_and_reload(
    synthetic_ranking_splits, tmp_path, objective
):
    _, train_ready, val_frame, val_labeled, val_targets = synthetic_ranking_splits

    ranker = LightGBMReranker(params=_fast_params(objective), seed=42)
    summary = ranker.fit(train_ready, val_frame=val_labeled)

    assert summary["objective"] == objective
    assert summary["best_iteration"] >= 1
    assert summary["n_train_rows"] == train_ready.height
    assert summary["n_val_rows"] == val_labeled.height
    assert "train" in summary["metrics"] and "val" in summary["metrics"]

    # Scores are finite float32 and identical between full and batched inference.
    scores_all = ranker.predict_scores(val_frame)
    scores_batched = ranker.predict_scores(val_frame, batch_size=17)
    assert scores_all.dtype == np.float32
    assert scores_all.shape == (val_frame.height,)
    assert np.isfinite(scores_all).all()
    assert np.allclose(scores_all, scores_batched, atol=1e-6)

    # Empty frame prediction returns an empty float32 array.
    empty_scores = ranker.predict_scores(val_frame.head(0))
    assert empty_scores.dtype == np.float32 and empty_scores.size == 0

    # Top-12 predictions match the Evaluation Parquet contract and cover every val user.
    top12 = ranker.predict_top_k(val_frame, top_k=12)
    val_users = set(val_targets["customer_idx"].to_list())
    assert set(top12["customer_idx"].to_list()) == val_users
    assert top12["rank"].min() == 1
    assert top12["rank"].max() <= 12

    out_parquet = tmp_path / f"lgbm_{objective}_val.parquet"
    exported = export_predictions(ranker.score_frame(val_frame), out_parquet, top_k=12)
    assert out_parquet.exists()
    assert exported.height == top12.height

    # Feature importance table has all features and non-negative gain.
    imp = ranker.feature_importance("gain")
    assert imp.columns == ["feature", "importance"]
    assert imp.height == len(FEATURE_COLS)
    assert (imp["importance"] >= 0.0).all()

    with pytest.raises(ValueError, match="importance_type"):
        ranker.feature_importance("invalid")
    with pytest.raises(ValueError, match="batch_size"):
        ranker.predict_scores(val_frame, batch_size=0)

    # Checkpoint save & reload produces identical scores and metadata.
    ckpt_dir = tmp_path / f"ckpt_{objective}"
    ranker.save(ckpt_dir, metadata={"train_split": "ranker_train", "variant": "full"})
    assert (ckpt_dir / "model.txt").exists()
    assert (ckpt_dir / "metadata.json").exists()

    reloaded = LightGBMReranker.load(ckpt_dir)
    assert reloaded.objective == objective
    assert reloaded.best_iteration == ranker.best_iteration
    reloaded_scores = reloaded.predict_scores(val_frame)
    assert np.allclose(scores_all, reloaded_scores, atol=1e-6)


# ---------- learning sanity check & no-val fit ----------

@pytest.mark.parametrize("objective", ["lambdarank", "binary"])
def test_lgbm_learns_clear_ranking_signal(objective):
    train_df = _make_clean_signal_frame(n_users=25, items_per_user=6, start_user=1)
    test_df = _make_clean_signal_frame(n_users=10, items_per_user=6, start_user=100)

    params = _fast_params(objective)
    params["n_estimators"] = 15
    ranker = LightGBMReranker(params=params, seed=7)
    summary = ranker.fit(train_df, val_frame=None)

    assert summary["n_val_rows"] == 0
    assert summary["best_iteration"] == 15

    # Positive article is always article_idx == 1; model should put it at rank 1 for every user.
    top1 = ranker.predict_top_k(test_df, top_k=1)
    assert top1.height == 10
    assert top1["article_idx"].to_list() == [1] * 10
