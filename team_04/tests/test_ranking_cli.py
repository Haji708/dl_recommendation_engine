"""End-to-end tests for the Ranking CLI (train.py) and comparison report (compare.py).

Runs purely on synthetic H&M data on CPU (takes a few seconds, no real data or GPU needed).
"""
from __future__ import annotations

import copy
from pathlib import Path

import polars as pl
import pytest

from src.data import api
from src.data.build import run as build_data
from src.ranking import (
    compare_runs,
    evaluate_predictions,
    evaluate_user_slices,
    load_config,
    run_inference,
    run_training,
    top_k_overlap,
)
from src.ranking.compare import _build_parser as compare_parser
from src.ranking.train import _build_parser as train_parser
from tests.test_data import COLD_CUST, cid, make_cfg, make_raw


def _make_fast_ranking_cfg(tmp: Path) -> dict:
    """Create a fast ranking config pointing all outputs into a temporary folder."""
    cfg = copy.deepcopy(load_config())
    cfg["paths"] = {
        "checkpoints": str(tmp / "checkpoints"),
        "runs_full": str(tmp / "runs" / "full"),
        "runs_dev": str(tmp / "runs" / "dev"),
        "candidates_full": str(tmp / "candidates" / "full"),
        "candidates_dev": str(tmp / "candidates" / "dev"),
        "predictions_full": str(tmp / "predictions" / "full"),
        "predictions_dev": str(tmp / "predictions" / "dev"),
    }
    cfg["protocol"]["max_candidates_train"] = 28
    cfg["protocol"]["max_candidates_eval"] = 20
    cfg["fallback_candidates"]["top_k"] = 28
    cfg["features"]["seq_len"] = 5
    cfg["lightgbm"].update({
        "num_leaves": 7,
        "min_child_samples": 2,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "n_estimators": 10,
        "early_stopping_rounds": 4,
    })
    cfg["neural"].update({
        "item_emb_dim": 8,
        "cat_emb_dim": 4,
        "cross_layers": 1,
        "hidden_dims": [16],
        "dropout": 0.0,
        "users_per_batch": 8,
        "batch_size": 64,
        "epochs": 2,
        "patience": 2,
    })
    return cfg


@pytest.fixture(scope="module")
def synthetic_cli_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hm_cli")
    make_raw(tmp / "raw")
    data_cfg = make_cfg(tmp)
    build_data(data_cfg, "full")
    ranking_cfg = _make_fast_ranking_cfg(tmp)
    cmap, _ = api.load_maps("full", data_cfg)
    c_idx = dict(zip(cmap["customer_id"], cmap["customer_idx"]))
    return tmp, data_cfg, ranking_cfg, c_idx


# ---------- metrics, slices, and overlap unit tests ----------

def test_evaluate_predictions_slices_and_overlap():
    targets = pl.DataFrame({
        "customer_idx": [1, 2],
        "articles": [[10, 20], [30]],
        "activity_bucket": ["0", "5-19"],
        "is_cold_user": [True, False],
        "is_cold_user_window": [True, False],
    })
    # User 1 gets 10 at rank 1 and 20 at rank 3 -> AP@12 = (1 + 2/3) / 2 = 5/6, Recall = 1.0
    # User 2 has no predictions -> AP@12 = 0.0, Recall = 0.0
    preds_a = pl.DataFrame({
        "customer_idx": [1, 1, 1],
        "article_idx": [10, 99, 20],
        "rank": [1, 2, 3],
        "score": [0.9, 0.5, 0.4],
    })
    metrics = evaluate_predictions(preds_a, targets, k=12)
    assert metrics["n_users"] == 2
    assert metrics["n_users_with_preds"] == 1
    assert metrics["map@12"] == pytest.approx(((1.0 + 2.0 / 3.0) / 2.0) / 2.0, abs=1e-6)
    assert metrics["recall@12"] == pytest.approx(0.5, abs=1e-6)

    slices = evaluate_user_slices(preds_a, targets, k=12)
    assert slices["activity_bucket"]["0"]["n"] == 1
    assert slices["activity_bucket"]["5-19"]["n"] == 1
    assert slices["activity_bucket"]["1-4"]["n"] == 0
    assert slices["activity_bucket"]["1-4"]["map@12"] is None
    assert slices["is_cold_user"]["true"]["map@12"] == pytest.approx(5.0 / 6.0, abs=1e-6)
    assert slices["is_cold_user"]["false"]["map@12"] == pytest.approx(0.0, abs=1e-6)

    # Overlap between preds_a and preds_b for user 1: {10, 99, 20} vs {10, 88, 20} -> Jaccard 2/4 = 0.5
    preds_b = pl.DataFrame({
        "customer_idx": [1, 1, 1],
        "article_idx": [10, 88, 20],
        "rank": [1, 2, 3],
        "score": [0.8, 0.6, 0.3],
    })
    ov = top_k_overlap(preds_a, preds_b, k=12)
    assert ov["n_users"] == 1.0
    assert ov["mean_jaccard@12"] == pytest.approx(0.5)
    assert ov["top1_agreement"] == pytest.approx(1.0)


# ---------- protocol locks and parser safety ----------

def test_cli_test_lock_and_leakage_guard(synthetic_cli_env):
    _, data_cfg, ranking_cfg, _ = synthetic_cli_env

    # Test split is refused without confirm_test=True.
    with pytest.raises(ValueError, match="locked"):
        run_training(
            model_family="lightgbm",
            variant="full",
            train_split="val",
            eval_split="test",
            confirm_test=False,
            ranking_cfg=ranking_cfg,
            data_cfg=data_cfg,
        )

    # Evaluating on the same split as training is refused (strict=True).
    with pytest.raises(ValueError, match="strictly later split"):
        run_training(
            model_family="lightgbm",
            variant="full",
            train_split="val",
            eval_split="val",
            ranking_cfg=ranking_cfg,
            data_cfg=data_cfg,
        )

    # Argument parser disables prefix matching (so "--con" cannot act as "--confirm-test").
    with pytest.raises(SystemExit):
        train_parser().parse_args(["--model", "lightgbm", "--con"])
    assert compare_parser().parse_args(["--variant", "dev", "--split", "val"]).variant == "dev"


# ---------- full end-to-end training, inference, serve, and comparison ----------

def test_end_to_end_train_inference_and_compare(synthetic_cli_env):
    tmp, data_cfg, ranking_cfg, c_idx = synthetic_cli_env

    # 1. Train LightGBM (lambdarank) on ranker_train -> val.
    lgb_run = run_training(
        model_family="lightgbm",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert lgb_run["run_name"] == "lgbm_lambdarank"
    assert lgb_run["early_stopping_used"] is True
    assert Path(lgb_run["predictions_path"]).is_file()
    assert Path(lgb_run["run_log_path"]).is_file()
    assert "top_feature_importance" in lgb_run
    assert lgb_run["metrics"]["n_users"] > 0

    # 2. Train Neural (listnet) on the same split -> reuses cached fallback candidates!
    nn_run = run_training(
        model_family="neural",
        variant="full",
        train_split="ranker_train",
        eval_split="val",
        device="cpu",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert nn_run["run_name"] == "neural_listnet"
    assert nn_run["candidates"]["train_source"].startswith("fallback_cached:")
    assert nn_run["candidates"]["eval_source"].startswith("fallback_cached:")
    assert Path(nn_run["predictions_path"]).is_file()
    assert Path(nn_run["run_log_path"]).is_file()

    # 3. Inference-only mode reproduces val metrics and works on feature-only 'serve'.
    inf_val = run_inference(
        checkpoint_dir=lgb_run["checkpoint_dir"],
        eval_split="val",
        variant="full",
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
        preds_out=tmp / "inf_lgb_val.parquet",
    )
    assert inf_val["metrics"]["map@12"] == pytest.approx(lgb_run["metrics"]["map@12"], abs=1e-6)

    serve_users = [c_idx[cid(1)], c_idx[cid(COLD_CUST)]]
    inf_serve = run_inference(
        checkpoint_dir=nn_run["checkpoint_dir"],
        eval_split="serve",
        variant="full",
        users=serve_users,
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
        preds_out=tmp / "inf_nn_serve.parquet",
        device="cpu",
    )
    assert inf_serve["metrics"] == {}
    serve_preds = pl.read_parquet(inf_serve["predictions_path"])
    assert set(serve_preds["customer_idx"].to_list()) == set(serve_users)

    # 4. Locked test run works with confirm_test=True and disables early stopping on test labels.
    test_run = run_training(
        model_family="lightgbm",
        variant="full",
        train_split="val",
        eval_split="test",
        confirm_test=True,
        ranking_cfg=ranking_cfg,
        data_cfg=data_cfg,
    )
    assert test_run["early_stopping_used"] is False
    assert test_run["metrics"]["n_users"] > 0

    # 5. Compare LightGBM vs Neural runs and generate Markdown, LaTeX, and PNG artifacts.
    report_dir = tmp / "report"
    comp = compare_runs(
        variant="full",
        split="val",
        ranking_cfg=ranking_cfg,
        report_root=report_dir,
    )
    assert comp["n_runs"] == 2
    assert len(comp["overlaps"]) == 1

    md_path = Path(comp["artifacts"]["markdown"])
    tex_path = Path(comp["artifacts"]["latex"])
    fig_path = Path(comp["artifacts"]["figure"])
    assert md_path.is_file() and tex_path.is_file() and fig_path.is_file()

    md_text = md_path.read_text()
    assert "lgbm_lambdarank" in md_text and "neural_listnet" in md_text
    assert "Top-12 Agreement" in md_text

    tex_text = tex_path.read_text()
    assert r"lgbm\_lambdarank" in tex_text and r"neural\_listnet" in tex_text
