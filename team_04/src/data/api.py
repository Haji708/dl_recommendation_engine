"""What the other modules import. Everything returns polars DataFrames.

    from src.data import api
    hist    = api.load_history("ranker_train")      # retriever training data, t_dat < cutoff
    targets = api.load_targets("val")              # ground truth + cold-user flags
    users   = api.load_user_features("val")
    items   = api.load_item_features("val")
    seqs    = api.load_user_sequences("val")
    X       = api.pad_sequences(seqs["seq"].to_list(), seq_len=50)

Set RECSYS_DATA=dev (or pass variant="dev") to use the 5% customer sample.
Split names: ranker_train, val, test (+ feature-only "serve").
Rule: anything trained or computed for split S may only use load_history(S)
or the features of S. Never read targets of a split to build its inputs.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl

from .config import Paths, cutoff_of, default_variant, history_start, load_config


def _ctx(variant: str | None, cfg: dict | None):
    cfg = cfg or load_config()
    return cfg, Paths(cfg, variant or default_variant())


def get_cutoff(split: str, cfg: dict | None = None) -> date:
    return cutoff_of(cfg or load_config(), split)


def check_fit(train_split: str, eval_split: str, cfg: dict | None = None, strict: bool = False) -> None:
    """Guard against training on data from the evaluated week or later.

    Retriever (trained on load_history(train_split)): strict=False, the same
    split is allowed, e.g. check_fit("ranker_train", "ranker_train").
    A retriever trained on load_history("val") must NOT generate candidates
    for "ranker_train".

    Reranker (fitted on the LABELS of train_split): strict=True, it may only be
    evaluated on a strictly later split, e.g. check_fit("val", "test", strict=True).
    """
    cfg = cfg or load_config()
    t, e = cutoff_of(cfg, train_split), cutoff_of(cfg, eval_split)
    if strict and t >= e:
        raise ValueError(f"model fitted on the labels of '{train_split}' cannot be evaluated on "
                         f"'{eval_split}': evaluate only on a strictly later split")
    if t > e:
        raise ValueError(f"model trained on '{train_split}' (data < {t}) is used for '{eval_split}' "
                         f"(target week starts {e}): its training data includes the evaluated week")


# ---------- ID maps and static tables ----------

def load_maps(variant=None, cfg=None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(customer_map, article_map): customer_id<->customer_idx, article_id<->article_idx."""
    _, P = _ctx(variant, cfg)
    return (pl.read_parquet(P.interim / "customer_map.parquet"),
            pl.read_parquet(P.interim / "article_map.parquet"))


def load_vocab(variant=None, cfg=None) -> dict[str, int]:
    """Embedding table sizes, e.g. vocab['article_idx'] -> nn.Embedding(vocab[...], d, padding_idx=0)."""
    _, P = _ctx(variant, cfg)
    return json.loads((P.interim / "vocab.json").read_text())


def load_articles(variant=None, cfg=None) -> pl.DataFrame:
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.interim / "articles.parquet")


def load_customers(variant=None, cfg=None) -> pl.DataFrame:
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.interim / "customers.parquet")


# ---------- interactions ----------

def load_transactions(variant=None, cfg=None, lazy: bool = True):
    """ALL transactions. Prefer load_history(split): it enforces the cutoff."""
    _, P = _ctx(variant, cfg)
    lf = pl.scan_parquet(P.interim / "transactions.parquet")
    return lf if lazy else lf.collect()


def load_history(split: str, variant=None, cfg=None, history_weeks="config", lazy: bool = False):
    """Transactions strictly before the split's cutoff, limited to the last
    `history_weeks` weeks (config default; pass None for all history)."""
    cfg, P = _ctx(variant, cfg)
    cutoff = cutoff_of(cfg, split)
    lf = pl.scan_parquet(P.interim / "transactions.parquet").filter(pl.col("t_dat") < pl.lit(cutoff))
    hs = history_start(cfg, cutoff, history_weeks)
    if hs is not None:
        lf = lf.filter(pl.col("t_dat") >= pl.lit(hs))
    return lf if lazy else lf.collect()


# ---------- ground truth ----------

def load_targets(split: str, variant=None, cfg=None) -> pl.DataFrame:
    """customer_idx, articles (list), n_items, n_cold_items, n_hist_purchases, n_hist_purchases_window,
    activity_bucket, is_cold_user, is_cold_user_window. Rows = the evaluation users of the split."""
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.split_dir(split) / "targets.parquet")


def load_target_pairs(split: str, variant=None, cfg=None) -> pl.DataFrame:
    """customer_idx, article_idx, is_cold_item, is_cold_item_window (one row per relevant pair)."""
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.split_dir(split) / "target_pairs.parquet")


def load_split_info(split: str, variant=None, cfg=None) -> dict:
    _, P = _ctx(variant, cfg)
    return json.loads((P.split_dir(split) / "split.json").read_text())


# ---------- features ----------

def load_user_features(split: str, variant=None, cfg=None) -> pl.DataFrame:
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.feature_dir(split) / "user_features.parquet")


def load_item_features(split: str, variant=None, cfg=None) -> pl.DataFrame:
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.feature_dir(split) / "item_features.parquet")


def load_user_sequences(split: str, variant=None, cfg=None) -> pl.DataFrame:
    """customer_idx, seq (most recent LAST), seq_len. Users without history have NO row:
    left-join on customer_idx before pad_sequences so rows stay aligned."""
    _, P = _ctx(variant, cfg)
    return pl.read_parquet(P.feature_dir(split) / "user_seq.parquet")


def pad_sequences(seqs: list[list[int] | None], seq_len: int) -> np.ndarray:
    """Left-pad with 0 to shape (n, seq_len), keeping the most recent items on the right."""
    out = np.zeros((len(seqs), seq_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        if s:
            s = s[-seq_len:]
            out[i, seq_len - len(s):] = s
    return out
