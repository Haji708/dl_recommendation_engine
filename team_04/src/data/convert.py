"""Step 1: raw Kaggle CSVs -> typed Parquet + ID maps + categorical vocabularies.

Outputs (in <out>/interim/):
  customer_map.parquet   customer_id (64-char hash) <-> customer_idx (Int32, 1..N)
  article_map.parquet    article_id (10-char string, leading zero kept) <-> article_idx (Int32, 1..M)
  transactions.parquet   tx_id, t_dat, customer_idx, article_idx, price, sales_channel_id
  customers.parquet      customer_idx + cleaned static attributes + *_code columns
  articles.parquet       article_idx + metadata + *_code columns
  vocab.json             embedding table sizes per categorical column (codes 0..size-1)
  meta.json              row counts, date range, variant

Index 0 is reserved everywhere for padding / unknown, so embedding tables of
size (max_idx + 1) can use padding_idx=0.
ID maps are always built from the FULL customers/articles tables, so the dev
sample and the full data share identical indices.
"""
from __future__ import annotations

import json

import polars as pl

from .config import Paths


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:  # older polars without the engine argument
        return lf.collect()


def _make_map(df: pl.DataFrame, id_col: str, idx_col: str) -> pl.DataFrame:
    return (
        df.select(id_col).unique().drop_nulls().sort(id_col)
        .with_row_index(idx_col, offset=1)
        .with_columns(pl.col(idx_col).cast(pl.Int32))
        .select(idx_col, id_col)
    )


def encode_categorical(df: pl.DataFrame, col: str, idx_col: str) -> tuple[pl.DataFrame, int]:
    """Add `<col>_code`: dense codes 1..K in sorted order of the string value, 0 = null.

    Returns the frame (sorted by idx_col) and the vocabulary size K + 1.
    """
    code = f"{col}_code"
    vocab = (
        df.select(pl.col(col).cast(pl.Utf8).alias("__v")).drop_nulls().unique().sort("__v")
        .with_row_index(code, offset=1)
        .with_columns(pl.col(code).cast(pl.Int32))
    )
    out = (
        df.with_columns(pl.col(col).cast(pl.Utf8).alias("__v"))
        .join(vocab, on="__v", how="left")
        .drop("__v")
        .with_columns(pl.col(code).fill_null(0))
        .sort(idx_col)
    )
    return out, vocab.height + 1


def _clean_customers(customers: pl.DataFrame) -> pl.DataFrame:
    return customers.with_columns(
        pl.col("FN").fill_null(0).cast(pl.Int8),
        pl.col("Active").fill_null(0).cast(pl.Int8),
        pl.col("club_member_status").fill_null("UNKNOWN"),
        # the raw column mixes "NONE", "None" and null
        pl.col("fashion_news_frequency").str.to_uppercase().fill_null("UNKNOWN"),
        pl.col("age").cast(pl.Float32),
    )


def build_interim(cfg: dict, variant: str = "full") -> dict:
    P = Paths(cfg, variant)
    P.interim.mkdir(parents=True, exist_ok=True)

    # --- static tables + ID maps (always from the full tables) ---
    customers = pl.read_csv(
        P.raw / "customers.csv",
        schema_overrides={"customer_id": pl.Utf8, "postal_code": pl.Utf8},
    )
    articles = pl.read_csv(P.raw / "articles.csv", schema_overrides={"article_id": pl.Utf8})

    cmap = _make_map(customers, "customer_id", "customer_idx")
    amap = _make_map(articles, "article_id", "article_idx")
    cmap.write_parquet(P.interim / "customer_map.parquet")
    amap.write_parquet(P.interim / "article_map.parquet")

    vocab = {"customer_idx": cmap.height + 1, "article_idx": amap.height + 1}

    customers = _clean_customers(customers.join(cmap, on="customer_id", how="left")).sort("customer_idx")
    for col in cfg["customer_cat_cols"]:
        customers, vocab[f"{col}_code"] = encode_categorical(customers, col, "customer_idx")
    customers.drop("customer_id").write_parquet(P.interim / "customers.parquet")

    articles = articles.join(amap, on="article_id", how="left").sort("article_idx")
    for col in cfg["article_cat_cols"]:
        articles, vocab[f"{col}_code"] = encode_categorical(articles, col, "article_idx")
    articles.write_parquet(P.interim / "articles.parquet")

    # --- transactions: stream the 3.5 GB CSV, swap hashes for int indices ---
    tx = (
        pl.scan_csv(
            P.raw / "transactions_train.csv",
            schema_overrides={
                "t_dat": pl.Utf8,
                "customer_id": pl.Utf8,
                "article_id": pl.Utf8,
                "price": pl.Float64,
                "sales_channel_id": pl.Int8,
            },
        )
        .with_row_index("tx_id")  # original file order, used to break same-day ties
        .join(cmap.lazy(), on="customer_id", how="left")
        .join(amap.lazy(), on="article_id", how="left")
        .select(
            pl.col("tx_id").cast(pl.Int64),
            pl.col("t_dat").str.to_date("%Y-%m-%d"),
            "customer_idx",
            "article_idx",
            pl.col("price").cast(pl.Float32),
            "sales_channel_id",
        )
    )
    n_raw = None
    if variant == "dev":
        every = int(cfg["dev_sample_every"])
        tx = tx.filter(pl.col("customer_idx") % every == 0)
    tx = _collect(tx).sort("tx_id")

    n_bad_c = tx["customer_idx"].null_count()
    n_bad_a = tx["article_idx"].null_count()
    if n_bad_c or n_bad_a:
        raise ValueError(f"{n_bad_c} transactions with unknown customer, {n_bad_a} with unknown article")

    if variant == "full":
        n_raw = int(pl.scan_csv(P.raw / "transactions_train.csv").select(pl.len()).collect().item())
        if n_raw != tx.height:
            raise ValueError(f"row count changed in conversion: raw {n_raw}, parquet {tx.height}")

    tx.write_parquet(P.interim / "transactions.parquet")

    meta = {
        "variant": variant,
        "n_transactions": tx.height,
        "n_transactions_raw": n_raw,
        "n_customers_total": cmap.height,
        "n_articles_total": amap.height,
        "n_customers_with_tx": tx["customer_idx"].n_unique(),
        "n_articles_with_tx": tx["article_idx"].n_unique(),
        "date_min": str(tx["t_dat"].min()),
        "date_max": str(tx["t_dat"].max()),
    }
    (P.interim / "vocab.json").write_text(json.dumps(vocab, indent=2))
    (P.interim / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
