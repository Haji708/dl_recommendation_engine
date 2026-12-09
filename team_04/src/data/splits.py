"""Step 2: time-based splits with ground truth and cold-start flags.

For a split with cutoff C (first day of the target week):
  history  = transactions with t_dat < C   (optionally only the last `history_weeks`)
  targets  = what each customer bought in [C, C + target_days)

History is NOT materialised per split (it would copy the transactions 3 times);
`api.load_history(split)` filters transactions.parquet on the fly, so every
module sees exactly the same window.

Outputs (in <out>/processed/<split>/):
  targets.parquet       one row per customer who bought in the target week:
                        customer_idx, articles (sorted unique list), n_items,
                        n_cold_items, n_hist_purchases, activity_bucket, is_cold_user
  target_pairs.parquet  customer_idx, article_idx, is_cold_item  (deduplicated)
  split.json            dates and sizes
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import polars as pl

from .config import Paths, history_start


def bucket_labels(edges: list[int]) -> list[str]:
    """[1, 5, 20] -> ['0', '1-4', '5-19', '20+']"""
    labels, lo = [], 0
    for e in edges:
        labels.append(str(lo) if e - 1 == lo else f"{lo}-{e - 1}")
        lo = e
    labels.append(f"{lo}+")
    return labels


def bucket_expr(col: str, edges: list[int]) -> pl.Expr:
    labels = bucket_labels(edges)
    expr = pl.when(pl.col(col) < edges[0]).then(pl.lit(labels[0]))
    for e, lab in zip(edges[1:], labels[1:-1]):
        expr = expr.when(pl.col(col) < e).then(pl.lit(lab))
    return expr.otherwise(pl.lit(labels[-1]))


def build_split(tx: pl.LazyFrame, cutoff: date, cfg: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    end = cutoff + timedelta(days=int(cfg["target_days"]))
    before = tx.filter(pl.col("t_dat") < pl.lit(cutoff))

    # items sold at least once before the cutoff (full history, not the truncated window)
    seen_items = before.select("article_idx").unique().with_columns(pl.lit(False).alias("is_cold_item"))
    pairs = (
        tx.filter((pl.col("t_dat") >= pl.lit(cutoff)) & (pl.col("t_dat") < pl.lit(end)))
        .select("customer_idx", "article_idx").unique()  # a 2-unit purchase is one relevant item
        .join(seen_items, on="article_idx", how="left")
        .with_columns(pl.col("is_cold_item").fill_null(True))
        .sort("customer_idx", "article_idx")
        .collect()
    )

    hist_counts = before.group_by("customer_idx").agg(pl.len().cast(pl.Int32).alias("n_hist_purchases"))
    targets = (
        pairs.lazy()
        .group_by("customer_idx")
        .agg(
            pl.col("article_idx").sort().alias("articles"),
            pl.len().cast(pl.Int32).alias("n_items"),
            pl.col("is_cold_item").sum().cast(pl.Int32).alias("n_cold_items"),
        )
        .join(hist_counts, on="customer_idx", how="left")
        .with_columns(pl.col("n_hist_purchases").fill_null(0))
        .with_columns(
            bucket_expr("n_hist_purchases", cfg["activity_edges"]).alias("activity_bucket"),
            (pl.col("n_hist_purchases") == 0).alias("is_cold_user"),
        )
        .sort("customer_idx")
        .collect()
    )

    hs = history_start(cfg, cutoff)
    info = {
        "cutoff": str(cutoff),
        "target_end_exclusive": str(end),
        "history_start": str(hs) if hs else None,
        "n_target_customers": targets.height,
        "n_target_pairs": pairs.height,
        "pct_cold_users": round(100 * targets["is_cold_user"].mean(), 2) if targets.height else 0.0,
        "pct_cold_item_pairs": round(100 * pairs["is_cold_item"].mean(), 2) if pairs.height else 0.0,
        "activity_buckets": dict(targets.group_by("activity_bucket").len().sort("activity_bucket").iter_rows()),
    }
    return targets, pairs, info


def build_splits(cfg: dict, variant: str = "full") -> dict:
    P = Paths(cfg, variant)
    tx = pl.scan_parquet(P.interim / "transactions.parquet")
    infos = {}
    for name, cutoff in cfg["splits"].items():
        targets, pairs, info = build_split(tx, cutoff, cfg)
        d = P.split_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        targets.write_parquet(d / "targets.parquet")
        pairs.write_parquet(d / "target_pairs.parquet")
        (d / "split.json").write_text(json.dumps({"name": name, **info}, indent=2))
        infos[name] = info
    return infos
