"""Unified CLI for training and running Stage-2 rerankers (LightGBM & Neural).

Examples (run from team_04/):
    # Dev sanity check (fallback candidates):
    python -m src.ranking.train --model lightgbm --variant dev
    python -m src.ranking.train --model neural --variant dev --device auto

    # Full validation run with Two-Tower retrieval candidates (on GPU server):
    python -m src.ranking.train --model lightgbm --variant full \
        --train-candidates cands_ranker_train.parquet --eval-candidates cands_val.parquet
    python -m src.ranking.train --model neural --variant full --device cuda \
        --train-candidates cands_ranker_train.parquet --eval-candidates cands_val.parquet

    # Ablations:
    python -m src.ranking.train --model lightgbm --objective binary --variant full
    python -m src.ranking.train --model neural --loss bce --variant full --device cuda

    # Final locked test run (refit on val labels, evaluate once on test):
    python -m src.ranking.train --model lightgbm --variant full \
        --train-split val --eval-split test --confirm-test

    # Inference-only from a saved checkpoint (e.g. for val or serve):
    python -m src.ranking.train --checkpoint checkpoints/ranking/full/lgbm_lambdarank_ranker_train \
        --eval-split serve --users 1 2 3 --variant full
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from src.data import api
from src.data.config import VARIANTS, default_variant

from .candidates import generate_fallback_candidates
from .compare import evaluate_predictions, evaluate_user_slices
from .config import RankingPaths, load_config
from .features import (
    FEATURE_SETS,
    attach_labels,
    build_ranking_frame,
    get_feature_columns,
    prepare_training_frame,
)
from .io import check_reranker_splits, export_predictions, load_candidates, normalize_candidates
from .lgbm_ranker import SUPPORTED_OBJECTIVES, LightGBMReranker


def _enforce_test_lock(eval_split: str, confirm_test: bool) -> None:
    if eval_split == "test" and not confirm_test:
        raise ValueError(
            "evaluating on 'test' is locked to prevent accidental test-set tuning; "
            "pass --confirm-test once all model choices are frozen on 'val'"
        )


def _resolve_candidates(
    split: str,
    candidates_path: str | Path | None,
    ranking_cfg: dict[str, Any],
    ranking_paths: RankingPaths,
    variant: str,
    data_cfg: dict[str, Any] | None,
    max_candidates: int,
    users: Sequence[int] | None = None,
    rebuild_candidates: bool = False,
) -> tuple[pl.DataFrame, str]:
    """Load external retrieval candidates or build/reuse cached fallback candidates."""
    if candidates_path is not None:
        path = Path(candidates_path)
        cands = load_candidates(path, max_candidates=max_candidates)
        return cands, str(path)

    fb_cfg = ranking_cfg.get("fallback_candidates", {})
    fb_top_k = max(int(fb_cfg.get("top_k", 100)), max_candidates)
    recent_k = int(fb_cfg.get("recent_k", 30))
    fav_group_k = int(fb_cfg.get("fav_group_k", 40))
    popular_k = int(fb_cfg.get("popular_k", 100))

    # Cache fallback candidates on disk when scoring a standard full split (no custom user subset).
    cache_path = ranking_paths.candidate_file(split, source="fallback") if users is None else None
    if cache_path is not None and cache_path.is_file() and not rebuild_candidates:
        cands = load_candidates(cache_path, max_candidates=max_candidates)
        return cands, f"fallback_cached:{cache_path}"

    raw_cands = generate_fallback_candidates(
        split=split,
        users=users,
        variant=variant,
        data_cfg=data_cfg,
        top_k=fb_top_k,
        recent_k=recent_k,
        fav_group_k=fav_group_k,
        popular_k=popular_k,
        out_path=cache_path,
    )
    cands = normalize_candidates(raw_cands, max_candidates=max_candidates)
    source_desc = f"fallback:{cache_path}" if cache_path is not None else "fallback:in_memory"
    return cands, source_desc


def _default_run_name(
    model_family: str,
    objective_or_loss: str,
    feature_set: str = "full",
    use_sequence: bool = True,
) -> str:
    prefix = "lgbm" if model_family == "lightgbm" else "neural"
    name = f"{prefix}_{objective_or_loss}"
    if feature_set != "full":
        name = f"{name}_{feature_set}"
    if model_family == "neural" and not use_sequence:
        name = f"{name}_no_seq"
    return name


def _build_split_features(
    cands: pl.DataFrame,
    split: str,
    ranking_cfg: dict[str, Any],
    variant: str,
    data_cfg: dict[str, Any] | None,
) -> pl.DataFrame:
    feat_cfg = ranking_cfg.get("features", {})
    history_weeks = feat_cfg.get("history_weeks", "config")
    price_eps = float(feat_cfg.get("price_eps", 1e-5))
    return build_ranking_frame(
        candidates=cands,
        split=split,
        variant=variant,
        data_cfg=data_cfg,
        history_weeks=history_weeks,
        price_eps=price_eps,
    )


def run_training(
    model_family: str,
    variant: str | None = None,
    train_split: str | None = None,
    eval_split: str | None = None,
    confirm_test: bool = False,
    ranking_cfg: dict[str, Any] | None = None,
    data_cfg: dict[str, Any] | None = None,
    train_candidates: str | Path | None = None,
    eval_candidates: str | Path | None = None,
    rebuild_candidates: bool = False,
    objective: str | None = None,
    loss: str | None = None,
    feature_set: str = "full",
    use_sequence: bool = True,
    device: str = "auto",
    run_name: str | None = None,
    preds_out: str | Path | None = None,
    scores_out: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    max_candidates_train: int | None = None,
    max_candidates_eval: int | None = None,
    max_negatives_per_user: int | None = None,
    n_estimators: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    use_early_stopping: bool = True,
) -> dict[str, Any]:
    """Train LightGBM or NeuralReranker, save checkpoint, export top-12 Parquet, and log run."""
    if model_family not in ("lightgbm", "neural"):
        raise ValueError(f"model_family must be 'lightgbm' or 'neural', got {model_family!r}")

    cfg = copy.deepcopy(ranking_cfg or load_config())
    if seed is not None:
        cfg["seed"] = int(seed)
    if n_estimators is not None:
        cfg["lightgbm"]["n_estimators"] = int(n_estimators)
    if epochs is not None:
        cfg["neural"]["epochs"] = int(epochs)
    if batch_size is not None:
        cfg["neural"]["batch_size"] = int(batch_size)

    v = variant or default_variant()
    proto = cfg["protocol"]
    t_split = train_split or str(proto["train_split"])
    e_split = eval_split or str(proto["eval_split"])
    top_k = int(proto["top_k_output"])

    _enforce_test_lock(e_split, confirm_test=confirm_test)
    check_reranker_splits(t_split, e_split, data_cfg=data_cfg)

    paths = RankingPaths(cfg, v)
    max_c_train = max_candidates_train or int(proto["max_candidates_train"])
    max_c_eval = max_candidates_eval or int(proto["max_candidates_eval"])
    max_neg = (
        max_negatives_per_user
        if max_negatives_per_user is not None
        else proto.get("max_negatives_per_user")
    )
    drop_zero_pos = bool(proto.get("drop_zero_positive_groups", True))

    # 1. Resolve candidates for both splits.
    t0 = time.perf_counter()
    train_cands, train_cand_src = _resolve_candidates(
        t_split, train_candidates, cfg, paths, v, data_cfg, max_c_train,
        rebuild_candidates=rebuild_candidates,
    )
    eval_cands, eval_cand_src = _resolve_candidates(
        e_split, eval_candidates, cfg, paths, v, data_cfg, max_c_eval,
        rebuild_candidates=rebuild_candidates,
    )
    cand_sec = time.perf_counter() - t0

    # 2. Build ranking features strictly from pre-cutoff history/features.
    t1 = time.perf_counter()
    train_frame = _build_split_features(train_cands, t_split, cfg, v, data_cfg)
    train_labeled = attach_labels(train_frame, t_split, variant=v, data_cfg=data_cfg)
    train_ready = prepare_training_frame(
        train_labeled,
        max_negatives_per_user=max_neg,
        drop_zero_positive_groups=drop_zero_pos,
        seed=int(cfg["seed"]),
    )

    eval_frame = _build_split_features(eval_cands, e_split, cfg, v, data_cfg)

    # Never touch test labels for early stopping! Only val is allowed for model selection.
    allow_es = use_early_stopping and (e_split == "val")
    val_labeled = (
        attach_labels(eval_frame, e_split, variant=v, data_cfg=data_cfg)
        if allow_es
        else None
    )
    feat_sec = time.perf_counter() - t1

    # 3. Fit chosen model family and score eval_frame.
    feature_cols, cat_cols = get_feature_columns(feature_set)
    feature_importance_top: list[dict[str, Any]] | None = None
    if model_family == "lightgbm":
        ranker = LightGBMReranker.from_config(
            cfg, objective=objective, feature_cols=feature_cols, categorical_cols=cat_cols
        )
        obj_or_loss = ranker.objective
        name = run_name or _default_run_name("lightgbm", obj_or_loss, feature_set=feature_set)

        t_train = time.perf_counter()
        train_summary = ranker.fit(train_ready, val_frame=val_labeled)
        train_sec = time.perf_counter() - t_train

        t_pred = time.perf_counter()
        scored_eval = ranker.score_frame(eval_frame, batch_size=500_000)
        pred_sec = time.perf_counter() - t_pred

        imp_df = ranker.feature_importance("gain").head(20)
        feature_importance_top = imp_df.to_dicts()
    else:
        from .neural_dataset import UserSequenceTable
        from .neural_ranker import NeuralReranker

        vocab = api.load_vocab(v, data_cfg)
        ranker = NeuralReranker.from_config(
            cfg,
            vocab=vocab,
            loss=loss,
            feature_cols=feature_cols,
            categorical_cols=cat_cols,
            device=device,
        )
        obj_or_loss = ranker.loss_name
        name = run_name or _default_run_name(
            "neural", obj_or_loss, feature_set=feature_set, use_sequence=use_sequence
        )

        seq_len = int(cfg.get("features", {}).get("seq_len", 50))
        if use_sequence:
            train_seqs = UserSequenceTable.from_split(
                t_split,
                users=train_ready["customer_idx"].unique(),
                seq_len=seq_len,
                variant=v,
                data_cfg=data_cfg,
            )
            eval_seqs = UserSequenceTable.from_split(
                e_split,
                users=eval_frame["customer_idx"].unique(),
                seq_len=seq_len,
                variant=v,
                data_cfg=data_cfg,
            )
        else:
            train_seqs = UserSequenceTable.empty(seq_len)
            eval_seqs = UserSequenceTable.empty(seq_len)

        t_train = time.perf_counter()
        train_summary = ranker.fit(
            train_ready,
            train_seqs=train_seqs,
            val_frame=val_labeled,
            val_seqs=eval_seqs if allow_es else None,
        )
        train_sec = time.perf_counter() - t_train

        t_pred = time.perf_counter()
        scored_eval = ranker.score_frame(eval_frame, seq_table=eval_seqs)
        pred_sec = time.perf_counter() - t_pred

    # 4. Save checkpoint and export Evaluation-compatible top-12 Parquet.
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir else paths.checkpoint_dir(name, t_split)
    pred_path = Path(preds_out) if preds_out else paths.prediction_file(e_split, name)

    ranker.save(
        ckpt_path,
        metadata={
            "run_name": name,
            "variant": v,
            "train_split": t_split,
            "eval_split": e_split,
            "feature_set": feature_set,
            "use_sequence": use_sequence if model_family == "neural" else False,
            "train_candidates": train_cand_src,
            "eval_candidates": eval_cand_src,
        },
    )
    exported = export_predictions(scored_eval, pred_path, top_k=top_k)

    raw_scores_path: str | None = None
    if scores_out is not None:
        s_path = Path(scores_out)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        scored_eval.write_parquet(s_path)
        raw_scores_path = str(s_path)

    # 5. Compute metrics & slices (unless eval_split is feature-only 'serve').
    metrics: dict[str, Any] = {}
    slices: dict[str, Any] = {}
    if e_split != "serve":
        targets = api.load_targets(e_split, v, data_cfg)
        metrics = evaluate_predictions(exported, targets, k=top_k)
        slices = evaluate_user_slices(exported, targets, k=top_k)

    rows_per_sec = float(eval_frame.height / max(pred_sec, 1e-6))
    run_record: dict[str, Any] = {
        "run_name": name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "variant": v,
        "model_family": model_family,
        "objective_or_loss": obj_or_loss,
        "feature_set": feature_set,
        "use_sequence": use_sequence if model_family == "neural" else False,
        "train_split": t_split,
        "eval_split": e_split,
        "early_stopping_used": allow_es,
        "candidates": {
            "train_source": train_cand_src,
            "eval_source": eval_cand_src,
            "max_candidates_train": max_c_train,
            "max_candidates_eval": max_c_eval,
        },
        "checkpoint_dir": str(ckpt_path),
        "predictions_path": str(pred_path),
        "scores_path": raw_scores_path,
        "n_exported_rows": int(exported.height),
        "train_summary": train_summary,
        "timings": {
            "candidates_sec": round(cand_sec, 3),
            "features_sec": round(feat_sec, 3),
            "train_sec": round(train_sec, 3),
            "predict_sec": round(pred_sec, 3),
            "eval_rows_per_sec": round(rows_per_sec, 1),
        },
        "metrics": metrics,
        "slices": slices,
    }
    if feature_importance_top is not None:
        run_record["top_feature_importance"] = feature_importance_top

    run_file = paths.run_file(e_split, name)
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(run_record, indent=2))
    run_record["run_log_path"] = str(run_file)
    return run_record


def run_inference(
    checkpoint_dir: str | Path,
    eval_split: str,
    variant: str | None = None,
    confirm_test: bool = False,
    ranking_cfg: dict[str, Any] | None = None,
    data_cfg: dict[str, Any] | None = None,
    eval_candidates: str | Path | None = None,
    users: Sequence[int] | None = None,
    preds_out: str | Path | None = None,
    max_candidates_eval: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Load a saved LightGBM or Neural checkpoint and export top-12 predictions."""
    _enforce_test_lock(eval_split, confirm_test=confirm_test)

    ckpt_path = Path(checkpoint_dir)
    meta = json.loads((ckpt_path / "metadata.json").read_text())
    model_type = str(meta["model_type"])
    saved_train_split = meta.get("metadata", {}).get("train_split")
    if saved_train_split:
        check_reranker_splits(saved_train_split, eval_split, data_cfg=data_cfg)

    cfg = copy.deepcopy(ranking_cfg or load_config())
    v = variant or default_variant()
    paths = RankingPaths(cfg, v)
    proto = cfg["protocol"]
    top_k = int(proto["top_k_output"])
    max_c_eval = max_candidates_eval or int(proto["max_candidates_eval"])

    eval_cands, eval_cand_src = _resolve_candidates(
        eval_split, eval_candidates, cfg, paths, v, data_cfg, max_c_eval, users=users
    )
    eval_frame = _build_split_features(eval_cands, eval_split, cfg, v, data_cfg)

    t_pred = time.perf_counter()
    if model_type == "lightgbm":
        ranker = LightGBMReranker.load(ckpt_path)
        scored = ranker.score_frame(eval_frame, batch_size=500_000)
    elif model_type == "neural":
        from .neural_dataset import UserSequenceTable
        from .neural_ranker import NeuralReranker

        ranker = NeuralReranker.load(ckpt_path, device=device)
        seq_len = int(ranker.params.get("seq_len", 50))
        use_seq = bool(meta.get("metadata", {}).get("use_sequence", True))
        if use_seq:
            eval_seqs = UserSequenceTable.from_split(
                eval_split,
                users=eval_frame["customer_idx"].unique(),
                seq_len=seq_len,
                variant=v,
                data_cfg=data_cfg,
            )
        else:
            eval_seqs = UserSequenceTable.empty(seq_len)
        scored = ranker.score_frame(eval_frame, seq_table=eval_seqs)
    else:
        raise ValueError(f"unknown checkpoint model_type {model_type!r}")
    pred_sec = time.perf_counter() - t_pred

    run_name = meta.get("metadata", {}).get("run_name", ckpt_path.name)
    out_path = Path(preds_out) if preds_out else paths.prediction_file(eval_split, run_name)
    exported = export_predictions(scored, out_path, top_k=top_k)

    metrics: dict[str, Any] = {}
    if eval_split != "serve":
        targets = api.load_targets(eval_split, v, data_cfg)
        metrics = evaluate_predictions(exported, targets, k=top_k)

    return {
        "run_name": run_name,
        "model_family": model_type,
        "variant": v,
        "eval_split": eval_split,
        "eval_candidates": eval_cand_src,
        "checkpoint_dir": str(ckpt_path),
        "predictions_path": str(out_path),
        "n_exported_rows": int(exported.height),
        "predict_sec": round(pred_sec, 3),
        "metrics": metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.ranking.train",
        description="Train or run a Stage-2 reranker (LightGBM or PyTorch DIN+DCNv2).",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=["lightgbm", "neural"], help="model family to train")
    mode.add_argument("--checkpoint", type=Path, help="existing checkpoint dir for inference-only mode")

    parser.add_argument("--config", type=Path, default=None, help="optional path to ranking.yaml")
    parser.add_argument("--variant", choices=VARIANTS, default=None, help="dev or full (default: RECSYS_DATA)")
    parser.add_argument("--train-split", choices=["ranker_train", "val"], default=None)
    parser.add_argument("--eval-split", choices=["val", "test", "serve"], default=None)
    parser.add_argument("--confirm-test", action="store_true", help="required for --eval-split test")

    parser.add_argument("--train-candidates", type=Path, default=None, help="external train candidate Parquet")
    parser.add_argument("--eval-candidates", type=Path, default=None, help="external eval candidate Parquet")
    parser.add_argument("--rebuild-candidates", action="store_true", help="ignore cached fallback candidates")
    parser.add_argument("--users", type=int, nargs="+", default=None, help="explicit customer_idx list (for serve)")

    parser.add_argument("--objective", choices=SUPPORTED_OBJECTIVES, default=None, help="LightGBM objective")
    parser.add_argument("--loss", choices=["listnet", "bce"], default=None, help="Neural loss function")
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SETS),
        default="full",
        help="feature subset for ablations (default: full)",
    )
    parser.add_argument(
        "--no-sequence",
        action="store_true",
        help="ablate DIN sequence attention by feeding empty user sequences (neural only)",
    )
    parser.add_argument("--device", default="auto", help="PyTorch device: auto, cuda, mps, cpu")
    parser.add_argument("--run-name", default=None, help="custom run identifier for outputs")
    parser.add_argument("--preds-out", type=Path, default=None, help="custom prediction Parquet path")
    parser.add_argument("--scores-out", type=Path, default=None, help="optional full scored-candidates Parquet")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="custom checkpoint output dir")

    parser.add_argument("--max-candidates-train", type=int, default=None)
    parser.add_argument("--max-candidates-eval", type=int, default=None)
    parser.add_argument("--max-negatives-per-user", type=int, default=None)
    parser.add_argument("--n-estimators", type=int, default=None, help="override LightGBM n_estimators")
    parser.add_argument("--epochs", type=int, default=None, help="override Neural epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="override Neural batch_size")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="disable early stopping on val (e.g. for fixed-epoch refits)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()

    if args.checkpoint is not None:
        eval_split = args.eval_split or "val"
        res = run_inference(
            checkpoint_dir=args.checkpoint,
            eval_split=eval_split,
            variant=args.variant,
            confirm_test=args.confirm_test,
            ranking_cfg=cfg,
            eval_candidates=args.eval_candidates,
            users=args.users,
            preds_out=args.preds_out,
            max_candidates_eval=args.max_candidates_eval,
            device=args.device,
        )
        print(f"Inference done ({res['model_family']}) -> {res['predictions_path']}")
        if res["metrics"]:
            m = res["metrics"]
            print(
                f"  MAP@12={m['map@12']:.5f}  NDCG@12={m['ndcg@12']:.5f}  "
                f"Recall@12={m['recall@12']:.5f}"
            )
        return 0

    res = run_training(
        model_family=args.model,
        variant=args.variant,
        train_split=args.train_split,
        eval_split=args.eval_split,
        confirm_test=args.confirm_test,
        ranking_cfg=cfg,
        train_candidates=args.train_candidates,
        eval_candidates=args.eval_candidates,
        rebuild_candidates=args.rebuild_candidates,
        objective=args.objective,
        loss=args.loss,
        feature_set=args.feature_set,
        use_sequence=not args.no_sequence,
        device=args.device,
        run_name=args.run_name,
        preds_out=args.preds_out,
        scores_out=args.scores_out,
        checkpoint_dir=args.checkpoint_dir,
        max_candidates_train=args.max_candidates_train,
        max_candidates_eval=args.max_candidates_eval,
        max_negatives_per_user=args.max_negatives_per_user,
        n_estimators=args.n_estimators,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_early_stopping=not args.no_early_stopping,
    )

    print(
        f"[{res['run_name']}] {res['variant']}: {res['train_split']} -> {res['eval_split']} "
        f"(train={res['timings']['train_sec']:.1f}s, pred={res['timings']['predict_sec']:.1f}s)"
    )
    if res["metrics"]:
        m = res["metrics"]
        print(
            f"  MAP@12={m['map@12']:.5f}  NDCG@12={m['ndcg@12']:.5f}  "
            f"Recall@12={m['recall@12']:.5f}"
        )
    print(f"  Predictions: {res['predictions_path']}")
    print(f"  Checkpoint:  {res['checkpoint_dir']}")
    print(f"  Run log:     {res['run_log_path']}")
    print(
        "  Official eval cmd: "
        f"python -m src.evaluation.evaluate --variant {res['variant']} --split {res['eval_split']} "
        f"--stage rerank --model {res['run_name']} --preds {res['predictions_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
