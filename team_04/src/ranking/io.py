"""Candidate loading, leakage protocol checks, and evaluation-compatible export.

Candidate Parquet contract (from Retrieval or fallback generator):
    customer_idx (int >= 1), article_idx (int >= 1), rank (int >= 1), score (optional float)

Prediction Parquet contract (consumed by src.evaluation.evaluate):
    customer_idx (Int32), article_idx (Int32), rank (Int32, 1..12, no ties), score (Float32)
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.data import api

PAD = 0
CANDIDATE_REQUIRED_COLS = ("customer_idx", "article_idx", "rank")
PREDICTION_COLS = ("customer_idx", "article_idx", "rank", "score")

NORMALIZED_CANDIDATE_SCHEMA = {
    "customer_idx": pl.Int32,
    "article_idx": pl.Int32,
    "retrieval_rank": pl.Int32,
    "retrieval_score": pl.Float32,
}

PREDICTION_SCHEMA = {
    "customer_idx": pl.Int32,
    "article_idx": pl.Int32,
    "rank": pl.Int32,
    "score": pl.Float32,
}


def _empty_normalized_candidates() -> pl.DataFrame:
    return pl.DataFrame(schema=NORMALIZED_CANDIDATE_SCHEMA)


def _empty_predictions() -> pl.DataFrame:
    return pl.DataFrame(schema=PREDICTION_SCHEMA)


def check_reranker_splits(
    train_split: str,
    eval_split: str,
    data_cfg: dict | None = None,
) -> None:
    """Enforce strict temporal ordering for label-fitted rerankers.

    A reranker fitted on the labels of `train_split` may ONLY be evaluated on a
    strictly later split (e.g. ranker_train -> val, val -> test, val -> serve).
    """
    api.check_fit(train_split, eval_split, cfg=data_cfg, strict=True)


def _validate_candidate_inputs(df: pl.DataFrame) -> None:
    missing = [col for col in CANDIDATE_REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"candidates missing required columns: {missing}")

    if df.height == 0:
        return

    for col in CANDIDATE_REQUIRED_COLS:
        dtype = df.schema[col]
        if not dtype.is_integer() or df[col].null_count() > 0:
            raise ValueError(f"candidates column {col!r} must hold non-null integers")

    invalid_mask = (
        (pl.col("customer_idx") < 0)
        | (pl.col("article_idx") < 0)
        | (pl.col("rank") < 1)
    )
    broken = df.filter(invalid_mask)
    if broken.height > 0:
        user_id, article_id, rank = broken.select(CANDIDATE_REQUIRED_COLS).row(0)
        raise ValueError(
            f"invalid candidate row (customer_idx={user_id}, article_idx={article_id}, rank={rank}): "
            "IDs must be >= 0 and rank must be >= 1"
        )


def _prepare_candidate_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Cast IDs/rank and derive or clean finite Float32 retrieval scores."""
    rr_fallback = (1.0 / (pl.col("rank").cast(pl.Float32) + 1.0)).cast(pl.Float32)

    if "score" in df.columns:
        score_dtype = df.schema["score"]
        if not score_dtype.is_numeric():
            raise ValueError(f"candidates column 'score' must be numeric, got {score_dtype}")
        score_col = pl.col("score").cast(pl.Float32)
    else:
        score_col = rr_fallback.alias("score")

    work = df.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col("rank").cast(pl.Int32),
        score_col,
    )

    # Drop padding rows before score cleaning and tie checking.
    work = work.filter((pl.col("customer_idx") != PAD) & (pl.col("article_idx") != PAD))
    if work.height == 0:
        return work

    # Replace NaN / +-inf with the user's minimum finite score, or RR fallback if all are non-finite.
    finite_score = pl.when(pl.col("score").is_finite()).then(pl.col("score")).otherwise(None)
    work = work.with_columns(finite_score.alias("score"))

    user_min_score = pl.col("score").min().over("customer_idx")
    filled_score = pl.col("score").fill_null(user_min_score).fill_null(rr_fallback)
    return work.with_columns(filled_score.cast(pl.Float32).alias("score"))


def _dedupe_and_check_ties(work: pl.DataFrame) -> pl.DataFrame:
    """Keep best rank for repeated (customer_idx, article_idx) pairs and reject rank ties."""
    ordered = work.sort(["customer_idx", "rank", "score"], descending=[False, False, True])
    deduped = ordered.unique(["customer_idx", "article_idx"], keep="first", maintain_order=True)

    rank_counts = deduped.group_by("customer_idx", "rank").len()
    ties = rank_counts.filter(pl.col("len") > 1)
    if ties.height > 0:
        user_id, tied_rank = ties.sort("customer_idx", "rank").select("customer_idx", "rank").row(0)
        raise ValueError(f"customer_idx={user_id} has duplicate candidate rank {tied_rank}")

    return deduped


def normalize_candidates(
    df: pl.DataFrame,
    max_candidates: int | None = None,
) -> pl.DataFrame:
    """Validate and normalize a candidate table into the ranking input schema.

    Returns a DataFrame sorted by (customer_idx, retrieval_rank) with columns:
        customer_idx (Int32), article_idx (Int32),
        retrieval_rank (Int32, dense 1..K), retrieval_score (Float32, finite)
    """
    if max_candidates is not None and max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}")

    _validate_candidate_inputs(df)
    if df.height == 0:
        return _empty_normalized_candidates()

    work = _prepare_candidate_scores(df)
    if work.height == 0:
        return _empty_normalized_candidates()

    work = _dedupe_and_check_ties(work)

    # Sort by original rank, assign contiguous 1-based retrieval_rank, and truncate if requested.
    work = work.sort(["customer_idx", "rank", "article_idx"])
    dense_rank = pl.int_range(1, pl.len() + 1, dtype=pl.Int32).over("customer_idx")
    work = work.with_columns(dense_rank.alias("retrieval_rank"))

    if max_candidates is not None:
        work = work.filter(pl.col("retrieval_rank") <= max_candidates)

    return work.select(
        "customer_idx",
        "article_idx",
        "retrieval_rank",
        pl.col("score").cast(pl.Float32).alias("retrieval_score"),
    )


def load_candidates(
    path: str | Path,
    max_candidates: int | None = None,
) -> pl.DataFrame:
    """Load a candidate Parquet file and normalize it for ranking."""
    df = pl.read_parquet(Path(path))
    return normalize_candidates(df, max_candidates=max_candidates)


def rank_predictions(
    df: pl.DataFrame,
    top_k: int = 12,
    score_col: str = "score",
) -> pl.DataFrame:
    """Rank scored (customer_idx, article_idx, score) pairs into the Evaluation Parquet contract.

    Rules (aligned with src/evaluation/README.md):
    - Padding IDs (0) are dropped; negative IDs raise ValueError.
    - NaN and non-finite scores are excluded (never ranked first).
    - Deterministic tie-breaking: higher score first, then smaller article_idx.
    - Repeated (customer_idx, article_idx) pairs keep the highest finite score.
    - 1-based unique rank per customer_idx, truncated to rank <= top_k.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    for col in ("customer_idx", "article_idx", score_col):
        if col not in df.columns:
            raise ValueError(f"predictions missing required column {col!r}")

    if df.height == 0:
        return _empty_predictions()

    for col in ("customer_idx", "article_idx"):
        if not df.schema[col].is_integer() or df[col].null_count() > 0:
            raise ValueError(f"predictions column {col!r} must hold non-null integers")

    bad_ids = df.filter((pl.col("customer_idx") < 0) | (pl.col("article_idx") < 0))
    if bad_ids.height > 0:
        user_id, article_id = bad_ids.select("customer_idx", "article_idx").row(0)
        raise ValueError(f"negative id in predictions: customer_idx={user_id}, article_idx={article_id}")

    work = df.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col(score_col).cast(pl.Float64).alias("score"),
    )
    work = work.filter((pl.col("customer_idx") != PAD) & (pl.col("article_idx") != PAD))

    # Drop NaN / +-inf so invalid scores never sort to the top.
    finite_score = pl.when(pl.col("score").is_finite()).then(pl.col("score")).otherwise(None)
    work = work.with_columns(finite_score.alias("score")).filter(pl.col("score").is_not_null())
    if work.height == 0:
        return _empty_predictions()

    # Sort deterministically, keep best score per (user, item), assign 1-based rank <= top_k.
    sorted_df = work.sort(
        ["customer_idx", "score", "article_idx"],
        descending=[False, True, False],
        nulls_last=True,
    )
    deduped = sorted_df.unique(["customer_idx", "article_idx"], keep="first", maintain_order=True)
    rank_expr = pl.int_range(1, pl.len() + 1, dtype=pl.Int32).over("customer_idx").alias("rank")
    top_df = deduped.with_columns(rank_expr).filter(pl.col("rank") <= top_k)

    return top_df.select(
        "customer_idx",
        "article_idx",
        "rank",
        pl.col("score").cast(pl.Float32),
    )


def export_predictions(
    df: pl.DataFrame,
    path: str | Path,
    top_k: int = 12,
    score_col: str = "score",
) -> pl.DataFrame:
    """Rank scored pairs and write the Evaluation-compatible Parquet file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranked = rank_predictions(df, top_k=top_k, score_col=score_col)
    ranked.write_parquet(out_path)
    return ranked
