from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import polars as pl

from src.ranking import (
    RankingPaths,
    generate_fallback_candidates,
    load_candidates,
    load_config,
    normalize_candidates,
    rank_predictions,
)


@dataclass(frozen=True)
class QuotaMergeConfig:
    fb_quota: int = 100
    tt_quota: int = 50
    max_candidates: int = 150
    rrf_k: float = 60.0
    tt_weight: float = 0.85
    tt_source: str = "twotower"
    fb_source: str = "fallback"
    merged_source: str = "merged_quota_tt_fb"


def merge_quota_union(
    tt_df: pl.DataFrame,
    fb_df: pl.DataFrame,
    fb_quota: int = 100,
    tt_quota: int = 50,
    max_candidates: int = 150,
    rrf_k: float = 60.0,
    tt_weight: float = 0.85,
) -> pl.DataFrame:
    """Quota-preserving union ported from notebooks/ranking_merged.ipynb (fb=100, tt=50, top_k=150)."""
    tt_norm = normalize_candidates(tt_df) if "retrieval_rank" not in tt_df.columns else tt_df
    fb_norm = normalize_candidates(fb_df) if "retrieval_rank" not in fb_df.columns else fb_df

    fb_part = fb_norm.filter(pl.col("retrieval_rank") <= fb_quota).select(
        "customer_idx",
        "article_idx",
        pl.lit(1).alias("_prio"),
        (1.0 / (rrf_k + pl.col("retrieval_rank").cast(pl.Float32))).alias("_rrf"),
    )
    tt_part = tt_norm.filter(pl.col("retrieval_rank") <= tt_quota).select(
        "customer_idx",
        "article_idx",
        pl.lit(2).alias("_prio"),
        (tt_weight / (rrf_k + pl.col("retrieval_rank").cast(pl.Float32))).alias("_rrf"),
    )

    merged = (
        pl.concat([fb_part, tt_part], how="vertical")
        .sort(["customer_idx", "_prio", "_rrf"], descending=[False, False, True])
        .unique(["customer_idx", "article_idx"], keep="first", maintain_order=True)
    )

    overlap_boost = (
        pl.concat(
            [
                fb_part.select("customer_idx", "article_idx", pl.col("_rrf").alias("s")),
                tt_part.select("customer_idx", "article_idx", pl.col("_rrf").alias("s")),
            ]
        )
        .group_by("customer_idx", "article_idx")
        .agg(pl.col("s").sum().cast(pl.Float32).alias("_score"))
    )

    scored = (
        merged.join(overlap_boost, on=["customer_idx", "article_idx"], how="left")
        .with_columns(
            (
                pl.col("_score").fill_null(pl.col("_rrf"))
                + (pl.lit(2.0) - pl.col("_prio").cast(pl.Float32)) * 10.0
            )
            .cast(pl.Float32)
            .alias("score")
        )
        .select("customer_idx", "article_idx", "score")
    )
    return rank_predictions(scored, top_k=max_candidates, score_col="score")


def load_or_make_fallback(
    paths: RankingPaths,
    split: str,
    variant: str,
    top_k: int,
    fb_source: str = "fallback",
) -> pl.DataFrame:
    fb_path = paths.candidate_file(split, source=fb_source)
    if fb_path.is_file():
        return load_candidates(fb_path, max_candidates=top_k)
    return generate_fallback_candidates(split=split, variant=variant, top_k=top_k, out_path=fb_path)


def build_and_save_merged_candidates(
    split: str,
    variant: str = "full",
    config: QuotaMergeConfig = QuotaMergeConfig(),
    out_path: Path | None = None,
) -> pl.DataFrame:
    cfg = load_config()
    paths = RankingPaths(cfg, variant)

    tt_df = load_candidates(
        paths.candidate_file(split, source=config.tt_source),
        max_candidates=config.fb_quota,
    )
    fb_df = load_or_make_fallback(
        paths=paths,
        split=split,
        variant=variant,
        top_k=config.fb_quota,
        fb_source=config.fb_source,
    )
    merged = merge_quota_union(
        tt_df=tt_df,
        fb_df=fb_df,
        fb_quota=config.fb_quota,
        tt_quota=config.tt_quota,
        max_candidates=config.max_candidates,
        rrf_k=config.rrf_k,
        tt_weight=config.tt_weight,
    )
    target = out_path or paths.candidate_file(split, source=config.merged_source)
    target.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(target)
    return merged