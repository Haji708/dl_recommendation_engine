"""Hybrid ensemble blending LightGBM and Neural reranker predictions.

Supports two scale-safe fusion methods:
  - rrf    : Reciprocal Rank Fusion  w / (k + rank_a) + (1 - w) / (k + rank_b)
  - zscore : Per-user z-score blend  w * z(score_a) + (1 - w) * z(score_b)

Usage (from team_04/):
    python -m src.ranking.blend --variant full --split val --tune-weight \
        --preds-a data/predictions/ranking/lgbm_lambdarank_val.parquet \
        --preds-b data/predictions/ranking/neural_listnet_val.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from src.data import api
from src.data.config import VARIANTS, default_variant

from .compare import evaluate_predictions, evaluate_user_slices
from .config import RankingPaths, load_config
from .io import PAD, export_predictions, rank_predictions

BLEND_METHODS = ("rrf", "zscore")
DEFAULT_TUNE_WEIGHTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def _prepare_rrf_terms(df: pl.DataFrame, rrf_k: float, col_name: str) -> pl.DataFrame:
    """Extract (customer_idx, article_idx) and its reciprocal rank contribution."""
    if "rank" in df.columns:
        work = df.select(
            pl.col("customer_idx").cast(pl.Int32),
            pl.col("article_idx").cast(pl.Int32),
            pl.col("rank").cast(pl.Float32),
        )
        work = work.filter((pl.col("customer_idx") != PAD) & (pl.col("article_idx") != PAD))
        work = work.group_by("customer_idx", "article_idx").agg(pl.col("rank").min())
    else:
        ranked = rank_predictions(df, top_k=max(df.height, 1), score_col="score")
        work = ranked.select(
            "customer_idx",
            "article_idx",
            pl.col("rank").cast(pl.Float32),
        )

    term = (1.0 / (float(rrf_k) + pl.col("rank"))).cast(pl.Float32)
    return work.select("customer_idx", "article_idx", term.alias(col_name))


def _prepare_zscore_terms(df: pl.DataFrame, col_name: str) -> pl.DataFrame:
    """Standardize each user's finite scores to zero mean and unit variance."""
    if "score" not in df.columns:
        raise ValueError("zscore blend requires a 'score' column in both prediction tables")

    work = df.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col("score").cast(pl.Float32),
    )
    work = work.filter((pl.col("customer_idx") != PAD) & (pl.col("article_idx") != PAD))
    work = work.filter(pl.col("score").is_finite())
    work = work.group_by("customer_idx", "article_idx").agg(pl.col("score").max())

    if work.height == 0:
        return pl.DataFrame(
            schema={"customer_idx": pl.Int32, "article_idx": pl.Int32, col_name: pl.Float32}
        )

    with_stats = work.with_columns(
        pl.col("score").mean().over("customer_idx").alias("_mean"),
        pl.col("score").std(ddof=0).over("customer_idx").alias("_std"),
    )
    z_expr = (
        pl.when(pl.col("_std") > 1e-6)
        .then((pl.col("score") - pl.col("_mean")) / pl.col("_std"))
        .otherwise(0.0)
        .cast(pl.Float32)
    )
    return with_stats.select("customer_idx", "article_idx", z_expr.alias(col_name))


def blend_predictions(
    preds_a: pl.DataFrame,
    preds_b: pl.DataFrame,
    weight_a: float = 0.5,
    method: str = "rrf",
    rrf_k: float = 60.0,
    missing_z_penalty: float = -2.0,
    top_k: int = 12,
) -> pl.DataFrame:
    """Combine two prediction DataFrames into a top-K Evaluation-compatible DataFrame."""
    if method not in BLEND_METHODS:
        raise ValueError(f"method must be one of {BLEND_METHODS}, got {method!r}")
    if not (0.0 <= weight_a <= 1.0):
        raise ValueError(f"weight_a must be in [0, 1], got {weight_a}")
    if rrf_k <= 0.0:
        raise ValueError(f"rrf_k must be > 0, got {rrf_k}")

    weight_b = 1.0 - float(weight_a)
    if method == "rrf":
        left = _prepare_rrf_terms(preds_a, rrf_k=rrf_k, col_name="_val_a")
        right = _prepare_rrf_terms(preds_b, rrf_k=rrf_k, col_name="_val_b")
        fill_value = 0.0
    else:
        left = _prepare_zscore_terms(preds_a, col_name="_val_a")
        right = _prepare_zscore_terms(preds_b, col_name="_val_b")
        fill_value = float(missing_z_penalty)

    joined = left.join(right, on=["customer_idx", "article_idx"], how="full", coalesce=True)
    if joined.height == 0:
        return rank_predictions(
            pl.DataFrame(
                schema={"customer_idx": pl.Int32, "article_idx": pl.Int32, "score": pl.Float32}
            ),
            top_k=top_k,
        )

    score_a = pl.col("_val_a").fill_null(fill_value)
    score_b = pl.col("_val_b").fill_null(fill_value)
    blended = joined.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        (float(weight_a) * score_a + weight_b * score_b).cast(pl.Float32).alias("score"),
    )
    return rank_predictions(blended, top_k=top_k, score_col="score")


def tune_blend_weight(
    preds_a: pl.DataFrame,
    preds_b: pl.DataFrame,
    targets_df: pl.DataFrame,
    weights: Sequence[float] = DEFAULT_TUNE_WEIGHTS,
    method: str = "rrf",
    rrf_k: float = 60.0,
    top_k: int = 12,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep `weight_a` on validation targets and return (best_weight, sweep_results)."""
    if not weights:
        raise ValueError("weights sequence must not be empty")

    sweep: list[dict[str, Any]] = []
    best_weight = float(weights[0])
    best_map = -1.0

    for w in weights:
        blended = blend_predictions(
            preds_a, preds_b, weight_a=float(w), method=method, rrf_k=rrf_k, top_k=top_k
        )
        metrics = evaluate_predictions(blended, targets_df, k=top_k)
        map_score = float(metrics[f"map@{top_k}"])
        sweep.append({
            "weight_a": float(w),
            f"map@{top_k}": map_score,
            f"ndcg@{top_k}": float(metrics[f"ndcg@{top_k}"]),
            f"recall@{top_k}": float(metrics[f"recall@{top_k}"]),
        })
        if map_score > best_map + 1e-12:
            best_map = map_score
            best_weight = float(w)

    return best_weight, sweep


def run_blend(
    preds_a_path: str | Path,
    preds_b_path: str | Path,
    split: str = "val",
    variant: str | None = None,
    method: str = "rrf",
    weight_a: float = 0.5,
    tune_weight: bool = False,
    rrf_k: float = 60.0,
    confirm_test: bool = False,
    run_name: str | None = None,
    preds_out: str | Path | None = None,
    ranking_cfg: dict[str, Any] | None = None,
    data_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Blend two prediction Parquet files, export top-12 Parquet, and record a tracked run."""
    if split == "test" and not confirm_test:
        raise ValueError("blending on 'test' requires --confirm-test")
    if tune_weight and split != "val":
        raise ValueError(
            f"weight tuning is only allowed on 'val' (never on {split!r}); pass a fixed --weight"
        )

    cfg = ranking_cfg or load_config()
    v = variant or default_variant()
    paths = RankingPaths(cfg, v)
    top_k = int(cfg["protocol"]["top_k_output"])

    path_a = Path(preds_a_path)
    path_b = Path(preds_b_path)
    df_a = pl.read_parquet(path_a)
    df_b = pl.read_parquet(path_b)

    t0 = time.perf_counter()
    sweep: list[dict[str, Any]] | None = None
    chosen_weight = float(weight_a)
    targets = api.load_targets(split, v, data_cfg) if split != "serve" else None

    if tune_weight:
        assert targets is not None
        chosen_weight, sweep = tune_blend_weight(
            df_a, df_b, targets, method=method, rrf_k=rrf_k, top_k=top_k
        )

    blended = blend_predictions(
        df_a, df_b, weight_a=chosen_weight, method=method, rrf_k=rrf_k, top_k=top_k
    )
    blend_sec = time.perf_counter() - t0

    name = run_name or f"blend_{method}"
    out_path = Path(preds_out) if preds_out else paths.prediction_file(split, name)
    exported = export_predictions(blended, out_path, top_k=top_k)

    metrics: dict[str, Any] = {}
    slices: dict[str, Any] = {}
    if targets is not None:
        metrics = evaluate_predictions(exported, targets, k=top_k)
        slices = evaluate_user_slices(exported, targets, k=top_k)

    record: dict[str, Any] = {
        "run_name": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "variant": v,
        "model_family": "ensemble",
        "objective_or_loss": f"{method}(w={chosen_weight:.2f})",
        "eval_split": split,
        "inputs": {
            "preds_a": str(path_a),
            "preds_b": str(path_b),
            "method": method,
            "weight_a": chosen_weight,
            "rrf_k": float(rrf_k),
        },
        "predictions_path": str(out_path),
        "n_exported_rows": int(exported.height),
        "timings": {
            "train_sec": 0.0,
            "predict_sec": round(blend_sec, 3),
        },
        "metrics": metrics,
        "slices": slices,
    }
    if sweep is not None:
        record["weight_sweep"] = sweep

    run_file = paths.run_file(split, name)
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(record, indent=2))
    record["run_log_path"] = str(run_file)
    return record


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.ranking.blend",
        description="Blend LightGBM and Neural reranker predictions into a hybrid top-12 Parquet.",
        allow_abbrev=False,
    )
    parser.add_argument("--preds-a", type=Path, required=True, help="first prediction Parquet (e.g. LightGBM)")
    parser.add_argument("--preds-b", type=Path, required=True, help="second prediction Parquet (e.g. Neural)")
    parser.add_argument("--variant", choices=VARIANTS, default=None, help="dev or full (default: RECSYS_DATA)")
    parser.add_argument("--split", choices=["val", "test", "serve"], default="val")
    parser.add_argument("--confirm-test", action="store_true", help="required for --split test")
    parser.add_argument("--method", choices=BLEND_METHODS, default="rrf", help="rrf or zscore (default: rrf)")
    parser.add_argument("--weight", type=float, default=0.5, help="weight for preds-a in [0, 1]")
    parser.add_argument("--tune-weight", action="store_true", help="sweep weights on val to pick best MAP@12")
    parser.add_argument("--rrf-k", type=float, default=60.0, help="RRF damping constant (default: 60)")
    parser.add_argument("--run-name", default=None, help="custom run identifier")
    parser.add_argument("--preds-out", type=Path, default=None, help="custom output Parquet path")
    parser.add_argument("--config", type=Path, default=None, help="optional path to ranking.yaml")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    res = run_blend(
        preds_a_path=args.preds_a,
        preds_b_path=args.preds_b,
        split=args.split,
        variant=args.variant,
        method=args.method,
        weight_a=args.weight,
        tune_weight=args.tune_weight,
        rrf_k=args.rrf_k,
        confirm_test=args.confirm_test,
        run_name=args.run_name,
        preds_out=args.preds_out,
        ranking_cfg=cfg,
    )
    print(f"[{res['run_name']}] {res['objective_or_loss']} -> {res['predictions_path']}")
    if res["metrics"]:
        m = res["metrics"]
        print(
            f"  MAP@12={m['map@12']:.5f}  NDCG@12={m['ndcg@12']:.5f}  "
            f"Recall@12={m['recall@12']:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
