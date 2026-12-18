from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import polars as pl

CURRENT = Path(__file__).resolve()
TEAM_DIR = next((p for p in [CURRENT, *CURRENT.parents] if p.name == "team_04"), CURRENT.parent)
if str(TEAM_DIR) not in sys.path:
    sys.path.insert(0, str(TEAM_DIR))

from src.data import api
from src.ranking import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    LightGBMReranker,
    NeuralReranker,
    RankingPaths,
    UserSequenceTable,
    attach_labels,
    blend_predictions,
    build_ranking_frame,
    evaluate_predictions,
    export_predictions,
    load_candidates,
    load_config,
    normalize_candidates,
    rank_predictions,
)
from src.ranking.quota_merge import QuotaMergeConfig, build_and_save_merged_candidates

# Frozen hyperparameters verified from val sweep / metadata.json
FROZEN_LGBM_BEST_ITERATION = 309
FROZEN_NEURAL_BEST_EPOCH = 1
FROZEN_RRF_WEIGHT_A = 0.80
FROZEN_RRF_K = 60.0
FROZEN_FB_QUOTA = 100
FROZEN_TT_QUOTA = 50
FROZEN_MAX_CANDIDATES = 150


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _resolve_refit_params(
    paths: RankingPaths,
    val_split: str,
    n_estimators_arg: int | None,
    epochs_arg: int | None,
) -> tuple[int, int, float, float]:
    reranker_params = _load_json(paths.runs / val_split / "reranker_params.json")
    frozen = _load_json(paths.runs / val_split / "frozen_candidate.json")

    lgbm_ckpt_dir = Path(
        reranker_params.get("checkpoints", {}).get(
            "lgbm_lambdarank", paths.checkpoint_dir("lgbm_lambdarank", "ranker_train")
        )
    )
    nn_ckpt_dir = Path(
        reranker_params.get("checkpoints", {}).get(
            "neural_listnet", paths.checkpoint_dir("neural_listnet", "ranker_train")
        )
    )

    lgbm_meta = _load_json(lgbm_ckpt_dir / "metadata.json")
    nn_meta = _load_json(nn_ckpt_dir / "metadata.json")

    n_estimators = int(
        n_estimators_arg
        or lgbm_meta.get("best_iteration")
        or FROZEN_LGBM_BEST_ITERATION
    )
    epochs = int(
        epochs_arg
        or nn_meta.get("best_epoch")
        or FROZEN_NEURAL_BEST_EPOCH
    )

    blend_cfg = reranker_params.get("blend") or frozen.get("blend") or {}
    weight_a = float(blend_cfg.get("weight_a", FROZEN_RRF_WEIGHT_A))
    rrf_k = float(blend_cfg.get("rrf_k", FROZEN_RRF_K))
    return n_estimators, epochs, weight_a, rrf_k


def _export_twotower_top12(
    paths: RankingPaths,
    split: str,
    tt_source: str,
    top_k: int,
) -> tuple[Path, pl.DataFrame]:
    """Export twotower_05268_top12_{split}.parquet from TwoTower candidate file."""
    tt_cand_path = paths.candidate_file(split, source=tt_source)
    tt_raw = load_candidates(tt_cand_path, max_candidates=max(top_k, 100))
    tt_norm = normalize_candidates(tt_raw) if "retrieval_score" not in tt_raw.columns else tt_raw
    tt_scored = tt_norm.select(
        "customer_idx",
        "article_idx",
        pl.col("retrieval_score").cast(pl.Float32).alias("score"),
    )
    out_path = paths.prediction_file(split, "twotower_05268_top12")
    tt_top12 = export_predictions(rank_predictions(tt_scored, top_k=top_k, score_col="score"), out_path, top_k=top_k)
    return out_path, tt_top12


def _build_lgbm_reranker(feature_cols: list[str], categorical_cols: list[str], seed: int, n_estimators: int) -> LightGBMReranker:
    """Safely pass n_estimators=309 (never default 1000 trees) regardless of wrapper signature."""
    try:
        return LightGBMReranker(
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            seed=seed,
            params={"n_estimators": n_estimators},
        )
    except TypeError:
        return LightGBMReranker(
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            seed=seed,
            n_estimators=n_estimators,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refit on val labels and generate all 4 locked test deliverables for Team 04."
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--confirm-test", action="store_true", help="Required when --split test")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--refit-train-split", default="val", help="Split used to refit before test scoring (default: val)")
    parser.add_argument("--val-split", default="val", help="Split where frozen_candidate.json / metadata.json live")
    parser.add_argument("--tt-source", default="twotower")
    parser.add_argument("--fb-quota", type=int, default=FROZEN_FB_QUOTA)
    parser.add_argument("--tt-quota", type=int, default=FROZEN_TT_QUOTA)
    parser.add_argument("--max-candidates", type=int, default=FROZEN_MAX_CANDIDATES)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=None, help=f"Default: metadata.json or {FROZEN_LGBM_BEST_ITERATION}")
    parser.add_argument("--epochs", type=int, default=None, help=f"Default: metadata.json or {FROZEN_NEURAL_BEST_EPOCH}")
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_test:
        raise SystemExit("Refusing to run test scoring without --confirm-test.")

    cfg = load_config()
    paths = RankingPaths(cfg, args.variant)
    n_estimators, epochs, blend_weight, rrf_k = _resolve_refit_params(
        paths=paths,
        val_split=args.val_split,
        n_estimators_arg=args.n_estimators,
        epochs_arg=args.epochs,
    )

    merge_cfg = QuotaMergeConfig(
        fb_quota=args.fb_quota,
        tt_quota=args.tt_quota,
        max_candidates=args.max_candidates,
        rrf_k=rrf_k,
        tt_source=args.tt_source,
    )

    # 1) Export TwoTower top-12 for target split (twotower_05268_top12_test.parquet)
    tt_top12_path, _ = _export_twotower_top12(paths, split=args.split, tt_source=args.tt_source, top_k=args.top_k)

    # 2) Build quota-merged candidates (fb=100, tt=50, top_k=150) for refit-train (val) and eval (test)
    refit_merged = build_and_save_merged_candidates(args.refit_train_split, variant=args.variant, config=merge_cfg)
    eval_merged = build_and_save_merged_candidates(args.split, variant=args.variant, config=merge_cfg)

    refit_frame = build_ranking_frame(
        refit_merged, split=args.refit_train_split, variant=args.variant, max_candidates=args.max_candidates
    )
    refit_frame = attach_labels(refit_frame, split=args.refit_train_split, variant=args.variant)

    eval_frame = build_ranking_frame(
        eval_merged, split=args.split, variant=args.variant, max_candidates=args.max_candidates
    )

    # 3) Refit LightGBM on val labels with frozen best_iteration=309 (never default 1000)
    lgbm = _build_lgbm_reranker(
        feature_cols=FEATURE_COLS,
        categorical_cols=CATEGORICAL_COLS,
        seed=args.seed,
        n_estimators=n_estimators,
    )
    lgbm.fit(refit_frame)
    lgbm_path = paths.prediction_file(args.split, "lgbm_lambdarank")
    lgbm_top12 = export_predictions(lgbm.score_frame(eval_frame, batch_size=200_000), lgbm_path, top_k=args.top_k)

    # 4) Refit Neural ListNet (DIN-DCNv2) on val labels with frozen best_epoch=1
    vocab = api.load_vocab(args.variant)
    refit_seqs = UserSequenceTable.from_split(
        args.refit_train_split, users=refit_frame["customer_idx"].unique(), seq_len=args.seq_len, variant=args.variant
    )
    eval_seqs = UserSequenceTable.from_split(
        args.split, users=eval_frame["customer_idx"].unique(), seq_len=args.seq_len, variant=args.variant
    )
    nn_ranker = NeuralReranker(
        vocab=vocab,
        params={
            "seq_len": args.seq_len,
            "users_per_batch": 128,
            "batch_size": 4096,
            "lr": 1.5e-3,
            "epochs": epochs,
            "patience": epochs,
        },
        feature_cols=FEATURE_COLS,
        categorical_cols=CATEGORICAL_COLS,
        seed=args.seed,
        device="auto",
    )
    nn_ranker.fit(refit_frame, train_seqs=refit_seqs)
    nn_path = paths.prediction_file(args.split, "neural_listnet")
    nn_top12 = export_predictions(
        nn_ranker.score_frame(eval_frame, seq_table=eval_seqs, batch_size=4096), nn_path, top_k=args.top_k
    )

    # 5) Export locked RRF blend (w=0.80, k=60)
    blend_path = paths.prediction_file(args.split, "blend_rrf_locked")
    blend_top12 = export_predictions(
        blend_predictions(lgbm_top12, nn_top12, weight_a=blend_weight, method="rrf", rrf_k=rrf_k, top_k=args.top_k),
        blend_path,
        top_k=args.top_k,
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "refit_train_split": args.refit_train_split,
        "variant": args.variant,
        "refit_params": {
            "n_estimators": n_estimators,
            "epochs": epochs,
            "blend_weight_a": blend_weight,
            "rrf_k": rrf_k,
        },
        "merge_quota": {
            "fb_quota": args.fb_quota,
            "tt_quota": args.tt_quota,
            "max_candidates": args.max_candidates,
        },
        "outputs": {
            "twotower_05268_top12": str(tt_top12_path),
            "lgbm_lambdarank": str(lgbm_path),
            "neural_listnet": str(nn_path),
            "blend_rrf_locked": str(blend_path),
        },
    }

    try:
        targets = api.load_targets(args.split, args.variant)
        summary["metrics"] = {
            "lgbm_lambdarank": evaluate_predictions(lgbm_top12, targets, k=args.top_k),
            "neural_listnet": evaluate_predictions(nn_top12, targets, k=args.top_k),
            "blend_rrf_locked": evaluate_predictions(blend_top12, targets, k=args.top_k),
        }
    except Exception as exc:
        summary["metrics_note"] = f"Targets not scored for {args.split}: {exc}"

    out_summary = paths.runs / args.split / "refit_score_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()