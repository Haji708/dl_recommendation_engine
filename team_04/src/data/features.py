"""Step 3: user / item features and user purchase sequences "as of" a cutoff.

Every statistic uses only transactions with t_dat < cutoff (no leakage).
Static attributes (age, product type, ...) are time-independent.

Outputs (in <out>/features/<name>/), one folder per split + feature-only cutoff:
  item_features.parquet  article_idx, *_code, sales_1w, sales_4w, sales_hist, buyers_4w,
                         mean_price, days_since_first_sale, days_since_last_sale, is_cold_item
  user_features.parquet  customer_idx, age, age_bucket, FN, Active, *_code, n_purchases,
                         n_purchases_4w, n_distinct_articles, mean_price, days_since_last_purchase,
                         online_ratio, fav_index_group_no_code, is_cold_user
  user_seq.parquet       customer_idx, seq (last `seq_len` article_idx, most recent LAST), seq_len
  features.json          cutoff and column lists

Conventions: count features are 0 when there is no history; day features are
-1 when the event never happened; the is_cold_* flags mark those rows.
`sales_hist` (sales inside the `history_weeks` window) is the item popularity
for popularity-based negative sampling.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import polars as pl

from .config import Paths, all_cutoffs, collect, history_start


def _days_since(cutoff: date, col: str) -> pl.Expr:
    return (pl.lit(cutoff) - pl.col(col)).dt.total_days().fill_null(-1).cast(pl.Int32)


def build_item_features(tx: pl.LazyFrame, articles: pl.DataFrame, cutoff: date, cfg: dict) -> pl.DataFrame:
    before = tx.filter(pl.col("t_dat") < pl.lit(cutoff))
    w1 = cutoff - timedelta(days=7)
    w4 = cutoff - timedelta(days=28)
    hs = history_start(cfg, cutoff)
    sales_hist = (pl.col("t_dat") >= pl.lit(hs)).sum() if hs else pl.len()

    stats = before.group_by("article_idx").agg(
        (pl.col("t_dat") >= pl.lit(w1)).sum().cast(pl.Int32).alias("sales_1w"),
        (pl.col("t_dat") >= pl.lit(w4)).sum().cast(pl.Int32).alias("sales_4w"),
        sales_hist.cast(pl.Int32).alias("sales_hist"),
        pl.col("customer_idx").filter(pl.col("t_dat") >= pl.lit(w4)).n_unique().cast(pl.Int32).alias("buyers_4w"),
        pl.col("price").mean().cast(pl.Float32).alias("mean_price"),
        pl.col("t_dat").min().alias("first_sale"),
        pl.col("t_dat").max().alias("last_sale"),
    )

    stats = collect(stats)
    code_cols = [f"{c}_code" for c in cfg["article_cat_cols"]]
    items = (
        articles.lazy().select("article_idx", *code_cols)
        .join(stats.lazy(), on="article_idx", how="left")
        .with_columns(
            pl.col("sales_1w", "sales_4w", "sales_hist", "buyers_4w").fill_null(0),
            _days_since(cutoff, "first_sale").alias("days_since_first_sale"),
            _days_since(cutoff, "last_sale").alias("days_since_last_sale"),
            pl.col("first_sale").is_null().alias("is_cold_item"),
        )
        .drop("first_sale", "last_sale")
        .collect()
    )
    # cold items have no price history: use the median of known items
    return items.with_columns(pl.col("mean_price").fill_null(items["mean_price"].median())).sort("article_idx")


def build_user_features(
    tx: pl.LazyFrame, customers: pl.DataFrame, articles: pl.DataFrame, cutoff: date, cfg: dict
) -> pl.DataFrame:
    before = tx.filter(pl.col("t_dat") < pl.lit(cutoff))
    w4 = cutoff - timedelta(days=28)

    stats = before.group_by("customer_idx").agg(
        pl.len().cast(pl.Int32).alias("n_purchases"),
        (pl.col("t_dat") >= pl.lit(w4)).sum().cast(pl.Int32).alias("n_purchases_4w"),
        pl.col("article_idx").n_unique().cast(pl.Int32).alias("n_distinct_articles"),
        pl.col("price").mean().cast(pl.Float32).alias("mean_price"),
        pl.col("t_dat").max().alias("last_purchase"),
        (pl.col("sales_channel_id") == 2).mean().cast(pl.Float32).alias("online_ratio"),
    )
    stats = collect(stats)

    # favourite index group (Ladieswear, Menswear, ...): most purchases, ties -> smallest code
    fav_counts = collect(
        before.join(articles.lazy().select("article_idx", "index_group_no_code"), on="article_idx", how="left")
        .group_by("customer_idx", "index_group_no_code").agg(pl.len().alias("n"))
    )
    fav = fav_counts.lazy().group_by("customer_idx").agg(
        pl.col("index_group_no_code")
        .sort_by("n", "index_group_no_code", descending=[True, False])
        .first()
        .alias("fav_index_group_no_code")
    )

    age_median = customers["age"].median()
    code_cols = [f"{c}_code" for c in cfg["customer_cat_cols"]]
    edges = cfg["age_edges"]
    age_bucket = pl.when(pl.col("age").is_null()).then(0)
    for i, e in enumerate(edges):
        age_bucket = age_bucket.when(pl.col("age") < e).then(i + 1)
    age_bucket = age_bucket.otherwise(len(edges) + 1).cast(pl.Int32)

    users = (
        customers.lazy()
        .select(
            "customer_idx",
            age_bucket.alias("age_bucket"),
            pl.col("age").fill_null(age_median).cast(pl.Float32),
            "FN", "Active", *code_cols,
        )
        .join(stats.lazy(), on="customer_idx", how="left")
        .join(fav, on="customer_idx", how="left")
        .with_columns(
            pl.col("n_purchases", "n_purchases_4w", "n_distinct_articles", "fav_index_group_no_code").fill_null(0),
            pl.col("mean_price", "online_ratio").fill_null(0.0),
            _days_since(cutoff, "last_purchase").alias("days_since_last_purchase"),
            pl.col("last_purchase").is_null().alias("is_cold_user"),
        )
        .drop("last_purchase")
        .sort("customer_idx")
        .collect()
    )
    return users


def build_user_sequences(tx: pl.LazyFrame, cutoff: date, cfg: dict) -> pl.DataFrame:
    """Last `seq_len` purchased articles before the cutoff, oldest first, most recent LAST.

    Same article bought several times on the same day counts once; same-day
    purchases keep the original file order (tx_id).
    Users with no history have no row (treat a missing row as an empty sequence).
    """
    n = int(cfg["seq_len"])
    # Order is made explicit with sort_by inside the aggregation: since polars 2.0
    # collect() streams by default and group_by does not keep row order.
    return collect(
        tx.filter(pl.col("t_dat") < pl.lit(cutoff))
        .group_by("customer_idx", "t_dat", "article_idx").agg(pl.col("tx_id").min())
        .group_by("customer_idx")
        .agg(pl.col("article_idx").sort_by("t_dat", "tx_id").tail(n).alias("seq"))
        .with_columns(pl.col("seq").list.len().cast(pl.Int32).alias("seq_len"))
    ).sort("customer_idx")


def build_features(cfg: dict, variant: str = "full", names: list[str] | None = None) -> dict:
    P = Paths(cfg, variant)
    tx = pl.scan_parquet(P.interim / "transactions.parquet")
    customers = pl.read_parquet(P.interim / "customers.parquet")
    articles = pl.read_parquet(P.interim / "articles.parquet")
    if variant == "dev":  # keep only the sampled customers, not 1.37M fake cold users
        customers = customers.filter(pl.col("customer_idx") % int(cfg["dev_sample_every"]) == 0)

    out = {}
    for name, cutoff in all_cutoffs(cfg).items():
        if names and name not in names:
            continue
        d = P.feature_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        items = build_item_features(tx, articles, cutoff, cfg)
        users = build_user_features(tx, customers, articles, cutoff, cfg)
        seqs = build_user_sequences(tx, cutoff, cfg)
        items.write_parquet(d / "item_features.parquet")
        users.write_parquet(d / "user_features.parquet")
        seqs.write_parquet(d / "user_seq.parquet")
        info = {
            "name": name,
            "cutoff": str(cutoff),
            "item_columns": items.columns,
            "user_columns": users.columns,
            "n_items": items.height,
            "n_users": users.height,
            "n_users_with_seq": seqs.height,
        }
        (d / "features.json").write_text(json.dumps(info, indent=2))
        out[name] = info
    return out
