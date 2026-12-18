"""Leakage-free fallback candidate generator for the Ranking module.

Produces candidate Parquet tables in the exact Retrieval / Evaluation schema:
    customer_idx (Int32), article_idx (Int32), rank (Int32, 1..top_k), score (Float32)

All signals come strictly from t_dat < cutoff via src.data.api:
  1. User's recent distinct purchases (recency-weighted)
  2. Popular items within the user's favourite index group
  3. Global 1-week / 4-week / history popular items (covers cold users cleanly)
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from src.data import api
from src.data.config import load_config as load_data_config

from .io import PAD, rank_predictions

EMPTY_CANDIDATES_SCHEMA = {
    "customer_idx": pl.Int32,
    "article_idx": pl.Int32,
    "rank": pl.Int32,
    "score": pl.Float32,
}


def _empty_candidates() -> pl.DataFrame:
    return pl.DataFrame(schema=EMPTY_CANDIDATES_SCHEMA)


def _write_if_requested(df: pl.DataFrame, out_path: str | Path | None) -> None:
    if out_path is None:
        return
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def _resolve_users(
    split: str,
    users: Sequence[int] | pl.Series | None,
    variant: str | None,
    data_cfg: dict | None,
) -> pl.DataFrame:
    """Return a sorted, deduplicated 1-column DataFrame of non-padding customer_idx."""
    if users is None:
        cfg = data_cfg or load_data_config()
        if split not in cfg["splits"]:
            raise ValueError(f"split {split!r} has no target table; pass `users` explicitly")

        targets = api.load_targets(split, variant, cfg)
        user_df = targets.select(pl.col("customer_idx").cast(pl.Int32))
        user_df = user_df.filter(pl.col("customer_idx") != PAD)
        return user_df.unique().sort("customer_idx")

    raw_ids = users.to_list() if isinstance(users, pl.Series) else list(users)
    clean_ids: list[int] = []
    for raw_id in raw_ids:
        uid = int(raw_id)
        if uid < 0:
            raise ValueError("users must contain non-negative customer_idx values")
        if uid != PAD:
            clean_ids.append(uid)

    unique_ids = sorted(set(clean_ids))
    return pl.DataFrame({"customer_idx": unique_ids}, schema={"customer_idx": pl.Int32})


def _recent_purchase_candidates(
    user_df: pl.DataFrame,
    seqs: pl.DataFrame,
    recent_k: int,
) -> pl.DataFrame | None:
    """Source 1: up to `recent_k` most recent distinct purchases per user."""
    if recent_k <= 0 or seqs.height == 0:
        return None

    # Keep only requested users and reverse each sequence so most recent is first.
    user_seqs = seqs.join(user_df, on="customer_idx", how="semi")
    if user_seqs.height == 0:
        return None

    exploded = user_seqs.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("seq").list.reverse().alias("article_idx"),
    )
    exploded = exploded.explode("article_idx").drop_nulls("article_idx")
    exploded = exploded.filter(pl.col("article_idx") != PAD)
    if exploded.height == 0:
        return None

    # Record recency order explicitly before deduplicating repeated purchases.
    order_col = pl.int_range(0, pl.len()).over("customer_idx").alias("_ord")
    ordered = exploded.with_columns(order_col).sort(["customer_idx", "_ord"])
    deduped = ordered.unique(["customer_idx", "article_idx"], keep="first", maintain_order=True)

    # Keep top `recent_k` distinct articles per user and assign recency score in (3, 4].
    pos_col = pl.int_range(0, pl.len()).over("customer_idx").alias("_pos")
    top_recent = deduped.with_columns(pos_col).filter(pl.col("_pos") < recent_k)

    score_expr = (3.0 + 1.0 / (pl.col("_pos").cast(pl.Float32) + 1.0)).cast(pl.Float32)
    return top_recent.select(
        "customer_idx",
        pl.col("article_idx").cast(pl.Int32),
        score_expr.alias("score"),
    )


def _fav_group_candidates(
    user_df: pl.DataFrame,
    user_feats: pl.DataFrame,
    non_cold_items: pl.DataFrame,
    fav_group_k: int,
) -> pl.DataFrame | None:
    """Source 2: top popular items inside each user's favourite index group."""
    if fav_group_k <= 0 or non_cold_items.height == 0:
        return None

    # Rank items within each index_group_no_code by recent sales.
    items_with_group = non_cold_items.filter(pl.col("index_group_no_code") != PAD)
    if items_with_group.height == 0:
        return None

    sorted_items = items_with_group.sort(
        ["index_group_no_code", "sales_1w", "sales_4w", "sales_hist", "article_idx"],
        descending=[False, True, True, True, False],
    )
    pos_col = pl.int_range(0, pl.len()).over("index_group_no_code").alias("_pos")
    group_top = sorted_items.with_columns(pos_col).filter(pl.col("_pos") < fav_group_k)

    score_expr = (2.0 + 1.0 / (pl.col("_pos").cast(pl.Float32) + 1.0)).cast(pl.Float32)
    group_top = group_top.select(
        pl.col("index_group_no_code").cast(pl.Int32).alias("fav_index_group_no_code"),
        pl.col("article_idx").cast(pl.Int32),
        score_expr.alias("score"),
    )

    # Match each user to their favourite index group (skip users with unknown group 0).
    fav_lookup = user_feats.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("fav_index_group_no_code").cast(pl.Int32),
    )
    user_fav = user_df.join(fav_lookup, on="customer_idx", how="inner")
    user_fav = user_fav.filter(pl.col("fav_index_group_no_code") != PAD)
    if user_fav.height == 0:
        return None

    fav_cands = user_fav.join(group_top, on="fav_index_group_no_code", how="inner")
    if fav_cands.height == 0:
        return None
    return fav_cands.select("customer_idx", "article_idx", "score")


def _global_popular_candidates(
    user_df: pl.DataFrame,
    non_cold_items: pl.DataFrame,
    popular_k: int,
) -> pl.DataFrame | None:
    """Source 3: global popular items (also guarantees full lists for cold users)."""
    if popular_k <= 0 or non_cold_items.height == 0:
        return None

    sorted_items = non_cold_items.sort(
        ["sales_1w", "sales_4w", "sales_hist", "article_idx"],
        descending=[True, True, True, False],
    )
    top_items = sorted_items.head(popular_k)
    top_items = top_items.with_columns(pl.int_range(0, pl.len()).alias("_pos"))

    score_expr = (1.0 + 1.0 / (pl.col("_pos").cast(pl.Float32) + 1.0)).cast(pl.Float32)
    global_top = top_items.select(
        pl.col("article_idx").cast(pl.Int32),
        score_expr.alias("score"),
    )
    return user_df.join(global_top, how="cross")


def generate_fallback_candidates(
    split: str,
    users: Sequence[int] | pl.Series | None = None,
    variant: str | None = None,
    data_cfg: dict | None = None,
    top_k: int = 100,
    recent_k: int = 30,
    fav_group_k: int = 40,
    popular_k: int = 100,
    out_path: str | Path | None = None,
) -> pl.DataFrame:
    """Build multi-source leakage-free candidates for `split` (strictly t_dat < cutoff)."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if recent_k < 0 or fav_group_k < 0 or popular_k < 0:
        raise ValueError("source cutoffs (recent_k, fav_group_k, popular_k) must be >= 0")

    user_df = _resolve_users(split, users, variant, data_cfg)
    if user_df.height == 0:
        empty = _empty_candidates()
        _write_if_requested(empty, out_path)
        return empty

    items = api.load_item_features(split, variant, data_cfg)
    user_feats = api.load_user_features(split, variant, data_cfg)
    seqs = api.load_user_sequences(split, variant, data_cfg)
    non_cold_items = items.filter((pl.col("article_idx") != PAD) & (~pl.col("is_cold_item")))

    sources = [
        _recent_purchase_candidates(user_df, seqs, recent_k),
        _fav_group_candidates(user_df, user_feats, non_cold_items, fav_group_k),
        _global_popular_candidates(user_df, non_cold_items, max(top_k, popular_k)),
    ]
    parts = [part for part in sources if part is not None and part.height > 0]

    if not parts:
        result = _empty_candidates()
    else:
        combined = pl.concat(parts, how="vertical")
        # Sum scores when an article is supported by multiple sources.
        merged = combined.group_by("customer_idx", "article_idx").agg(
            pl.col("score").sum().cast(pl.Float32).alias("score")
        )
        result = rank_predictions(merged, top_k=top_k, score_col="score")

    _write_if_requested(result, out_path)
    return result
