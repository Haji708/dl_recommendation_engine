"""Tests for feature/sequence ablations and the LightGBM + Neural hybrid ensemble.

Runs purely on synthetic H&M data on CPU (no real data or GPU needed).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from src.data.build import run as build_data
from src.ranking import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    INTERACTION_NUM_COLS,
    RETRIEVAL_NUM_COLS,
    blend_predictions,
    compare_runs,
    get_feature_columns,
    run_blend,
    run_inference,
    run_training,
    tune_blend_weight,
)
from src.ranking.blend import _build_parser as blend_parser
from tests.test_data import make_cfg, make_raw
from tests.test_ranking_cli import _make_fast_ranking_cfg


@pytest.fixture(scope="module")
def ablation_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hm_ablation")
    make_raw(tmp / "raw")
    data_cfg = make_cfg(tmp)
    build_data(data_cfg, "full")
    ranking_cfg = _make_fast_ranking_cfg(tmp)
    return tmp, data_cfg, ranking_cfg


# ---------- feature set definitions ----------

def test_feature_sets_and_validation():
    full_cols, full_cats = get_feature_columns("full")
    assert full_cols == FEATURE_COLS
    assert full_cats == CATEGORICAL_COLS

    no_inter_cols, no_inter_cats = get_feature_columns("no_interactions")
    assert no_inter_cats == CATEGORICAL_COLS
    assert len(no_inter_cols) == len(FEATURE_COLS) - len(INTERACTION_NUM_COLS)
    assert set(no_inter_cols).isdisjoint(INTERACTION_NUM_COLS)

    no_ret_cols, _ = get_feature_columns("no_retrieval")
    assert len(no_ret_cols) == len(FEATURE_COLS) - len(RETRIEVAL_NUM_COLS)
    assert set(no_ret_cols).isdisjoint(RETRIEVAL_NUM_COLS)

    ret_only_cols, ret_only_cats = get_feature_columns("retrieval_only")
    assert ret_only_cols == RETRIEVAL_NUM_COLS
    assert ret_only_cats == ()

    with pytest.raises(ValueError, match="unknown feature_set"):
        get_feature_columns("does_not_exist")


# ---------- blend unit tests ----------

def test_blend_predictions_rrf_and_zscore():
    # User 1: model A prefers [10, 20], model B prefers [20, 30].
    preds_a = pl.DataFrame({
        "customer_idx": [1, 1],
        "article_idx": [10, 20],
        "rank": [1, 2],
        "score": [10.0, 2.0],
    })
    preds_b = pl.DataFrame({
        "customer_idx": [1, 1],
        "article_idx": [20, 30],
        "rank": [1, 2],
        "score": [0.9, 0.1],
    })

    # Equal-weight RRF: article 20 appears in BOTH lists (rank 2 + rank 1) so it must win #1.
    rrf = blend_predictions(preds_a, preds_b, weight_a=0.5, method="rrf", rrf_k=10.0, top_k=3)
    assert rrf["article_idx"].to_list() == [20, 10, 30]
    assert rrf["rank"].to_list() == [1, 2, 3]

    # Weight 1.0 recovers model A's top choice first.
    rrf_a = blend_predictions(preds_a, preds_b, weight_a=1.0, method="rrf", rrf_k=10.0, top_k=2)
    assert rrf_a["article_idx"].to_list() == [10, 20]

    # Z-score blend puts article 20 ahead of single-list articles when equally weighted.
    zs = blend_predictions(preds_a, preds_b, weight_a=0.5, method="zscore", top_k=3)
    assert zs["article_idx"][0] == 20
    assert zs["rank"].to_list() == [1, 2, 3]

    # Tuning picks weight_a = 1.0 when model A is perfect and model B misses.
    targets = pl.DataFrame({"customer_idx": [1], "articles": [[10]]})
    best_w, sweep = tune_blend_weight(
        preds_a, preds_b, targets, weights=(0.0, 0.5, 1.0), method="rrf", top_k=1
    )
    assert best_w == pytest.approx(1.0)
    assert len(sweep) == 3

    with pytest.raises(ValueError, match="method must be one of"):
        blend_predictions(preds_a, preds_b, method="invalid")
    with pytest.raises(ValueError, match="weight_a"):
        blend_predictions(preds_a, preds_b, weight_a=1.5)


def test_blend_safety_locks_and_parser():
    with pytest.raises(ValueError, match="--confirm-test"):
        run_blend("a.parquet", "b.parquet", split="test", confirm_test=False)
    with pytest.raises(ValueError, match="only allowed on 'val'"):
        run_blend("a.parquet", "b.parquet", split="test", confirm_test=True, tune_weight=True)
    with pytest.raises(SystemExit):
        blend_parser().parse_args(["--preds-a", "a.parquet", "--preds-b", "b.parquet", "--con"])


# ---------- end-to-end ablations + blend + comparison integration ----------

def test_end_to_end_ablations_and_hybrid_blend(ablation_env):
    tmp, data_cfg, ranking_cfg = ablation_env

    # 1. Full LightGBM + no_interactions ablation + retrieval_only ablation.
    lgb_full = run_training(
        model_family="lightgbm",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        scores_out=tmp / "lgb_scores_val.parquet",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert Path(lgb_full["scores_path"]).is_file()

    lgb_no_inter = run_training(
        model_family="lightgbm",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        feature_set="no_interactions",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert lgb_no_inter["run_name"] == "lgbm_lambdarank_no_interactions"
    assert lgb_no_inter["train_summary"]["n_features"] == len(FEATURE_COLS) - len(INTERACTION_NUM_COLS)

    # 2. Full Neural + DIN sequence ablation (--no-sequence) + retrieval_only (0 categoricals).
    nn_full = run_training(
        model_family="neural",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        device="cpu",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    nn_no_seq = run_training(
        model_family="neural",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        use_sequence=False,
        device="cpu",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert nn_no_seq["run_name"] == "neural_listnet_no_seq"
    assert nn_no_seq["use_sequence"] is False

    # Reloading no-sequence neural checkpoint preserves identical val metrics.
    inf_no_seq = run_inference(
        checkpoint_dir=nn_no_seq["checkpoint_dir"],
        eval_split="val",
        variant="full",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
        preds_out=tmp / "inf_no_seq.parquet",
        device="cpu",
    )
    assert inf_no_seq["metrics"]["map@12"] == pytest.approx(
        nn_no_seq["metrics"]["map@12"], abs=1e-6
    )

    nn_ret_only = run_training(
        model_family="neural",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        feature_set="retrieval_only",
        use_sequence=False,
        device="cpu",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert nn_ret_only["train_summary"]["n_features"] == len(RETRIEVAL_NUM_COLS)

    # 3. Tune hybrid RRF blend combining full LightGBM and full Neural predictions.
    blended = run_blend(
        preds_a_path=lgb_full["predictions_path"],
        preds_b_path=nn_full["predictions_path"],
        split="val",
        variant="full",
        method="rrf",
        tune_weight=True,
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert blended["model_family"] == "ensemble"
    assert Path(blended["predictions_path"]).is_file()
    assert Path(blended["run_log_path"]).is_file()
    assert len(blended["weight_sweep"]) > 1

    # 4. compare_runs picks up all models, ablations, and the hybrid ensemble together.
    comp = compare_runs(
        variant="full",
        split="val",
        ranking_cfg=ranking_cfg,
        report_root=tmp / "report",
    )
    assert comp["n_runs"] == 6
    md_text = Path(comp["artifacts"]["markdown"]).read_text()
    assert "blend_rrf" in md_text
    assert "lgbm_lambdarank_no_interactions" in md_text
    assert "neural_listnet_no_seq" in md_text
