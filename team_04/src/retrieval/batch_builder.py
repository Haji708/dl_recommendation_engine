from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import polars as pl
import torch

from team_04.src.data import api as data_api


def ensure_repo_on_path(anchor: Path | None = None) -> Path | None:
    """Add the directory containing `team_04` to `sys.path` if not already present."""
    start = (anchor or Path.cwd()).resolve()
    team_dir = next((p for p in [start, *start.parents] if p.name == "team_04"), None)
    if team_dir is not None:
        repo_root = str(team_dir.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
    return team_dir


def _clean_indices(series: pl.Series, upper_bound: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(valid_mask, int64_indices)` for non-null non-negative indices."""
    non_null = series.drop_nulls().cast(pl.Int64).to_numpy()
    if upper_bound is None:
        mask = non_null >= 0
    else:
        mask = (non_null >= 0) & (non_null < upper_bound)
    return mask, non_null[mask]


def build_lookup_tables(
    user_feat_df: pl.DataFrame,
    item_feat_df: pl.DataFrame,
    seqs_df: pl.DataFrame,
    item_code_cols: list[str],
    seq_len: int = 50,
    age_col: str = "age_bucket",
):
    max_u = int(user_feat_df["customer_idx"].drop_nulls().max()) if len(user_feat_df) > 0 else -1
    max_i = int(item_feat_df["article_idx"].drop_nulls().max()) if len(item_feat_df) > 0 else -1
    n_cust_rows = max(max_u + 1, 1)
    n_item_rows = max(max_i + 1, 1)

    age_lookup = np.zeros(n_cust_rows, dtype=np.int64)
    club_lookup = np.zeros(n_cust_rows, dtype=np.int64)

    if len(user_feat_df) > 0:
        u_raw = user_feat_df["customer_idx"].cast(pl.Int64).to_numpy()
        u_mask = (~np.isnan(user_feat_df["customer_idx"].cast(pl.Float64).to_numpy())) & (u_raw >= 0) & (u_raw < n_cust_rows)
        u_cust = u_raw[u_mask]
        if age_col in user_feat_df.columns:
            age_vals = user_feat_df[age_col].fill_null(0).cast(pl.Int64).to_numpy()[u_mask]
            age_lookup[u_cust] = np.maximum(age_vals, 0)
        if "club_member_status_code" in user_feat_df.columns:
            club_vals = user_feat_df["club_member_status_code"].fill_null(0).cast(pl.Int64).to_numpy()[u_mask]
            club_lookup[u_cust] = np.maximum(club_vals, 0)

    seq_lookup = np.zeros((n_cust_rows, seq_len), dtype=np.int64)
    if len(seqs_df) > 0:
        valid_rows = seqs_df.filter(
            pl.col("customer_idx").is_not_null() & (pl.col("customer_idx").cast(pl.Int64) >= 0) & (pl.col("customer_idx").cast(pl.Int64) < n_cust_rows)
        )
        if len(valid_rows) > 0:
            padded_seqs = np.asarray(data_api.pad_sequences(valid_rows["seq"].to_list(), seq_len), dtype=np.int64)
            s_cust = valid_rows["customer_idx"].cast(pl.Int64).to_numpy()
            seq_lookup[s_cust] = padded_seqs

    n_feat_cols = len(item_code_cols)
    feat_lookup = np.zeros((n_item_rows, n_feat_cols), dtype=np.int64)
    if len(item_feat_df) > 0 and n_feat_cols > 0:
        i_raw = item_feat_df["article_idx"].cast(pl.Int64).to_numpy()
        i_mask = (i_raw >= 0) & (i_raw < n_item_rows)
        i_art = i_raw[i_mask]
        feat_vals = item_feat_df.select(item_code_cols).fill_null(0).cast(pl.Int64).to_numpy()[i_mask]
        feat_lookup[i_art] = np.maximum(feat_vals, 0)

    return seq_lookup, age_lookup, club_lookup, feat_lookup


def build_price_bucket_lookup(
    hist_df: pl.DataFrame,
    n_item_rows: int,
    n_bins: int = 7,
) -> np.ndarray:
    lookup = np.zeros(n_item_rows, dtype=np.int64)
    if len(hist_df) == 0 or n_item_rows <= 0:
        return lookup

    stats = (
        hist_df.drop_nulls(["article_idx", "price"])
        .group_by("article_idx")
        .agg(pl.col("price").cast(pl.Float64).mean().alias("mean_price"))
    )
    if len(stats) == 0:
        return lookup

    art_raw = stats["article_idx"].cast(pl.Int64).to_numpy()
    prices_raw = stats["mean_price"].to_numpy()
    valid = (art_raw >= 0) & (art_raw < n_item_rows) & np.isfinite(prices_raw)
    if not np.any(valid):
        return lookup

    art_idx = art_raw[valid]
    prices = prices_raw[valid]

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(prices, quantiles)
    buckets = np.digitize(prices, edges, right=False) + 1
    lookup[art_idx] = buckets
    return lookup


def make_batch_inputs(
    batch_customer_idx,
    batch_article_idx,
    price_bucket_lookup: np.ndarray,
    seq_lookup: np.ndarray,
    age_lookup: np.ndarray,
    club_lookup: np.ndarray,
    feat_lookup: np.ndarray,
    device: str | torch.device = "cpu",
    include_customer_id: bool = False,
):
    c_idx = np.asarray(batch_customer_idx, dtype=np.int64)
    a_idx = np.asarray(batch_article_idx, dtype=np.int64)
    prices = np.asarray(price_bucket_lookup, dtype=np.int64)

    c = {
        "hist_item_ids": torch.from_numpy(seq_lookup[c_idx]).to(device=device, dtype=torch.long),
        "age_bucket_id": torch.from_numpy(age_lookup[c_idx]).to(device=device, dtype=torch.long),
        "club_id": torch.from_numpy(club_lookup[c_idx]).to(device=device, dtype=torch.long),
    }
    if include_customer_id:
        c["customer_id"] = torch.from_numpy(c_idx).to(device=device, dtype=torch.long)

    i = {
        "item_id": torch.from_numpy(a_idx).to(device=device, dtype=torch.long),
        "feat_ids": torch.from_numpy(feat_lookup[a_idx]).to(device=device, dtype=torch.long),
        "price_bucket_id": torch.from_numpy(prices[a_idx]).to(device=device, dtype=torch.long),
    }
    return c, i


def build_log_q(
    hist_df: pl.DataFrame,
    n_item_rows: int,
    device: str | torch.device = "cpu",
    smoothing: float = 1.0,
    power: float = 1.0,
) -> torch.Tensor:
    """Compute smoothed log item sampling probabilities from historical interactions."""
    counts = np.zeros(n_item_rows, dtype=np.float64)

    if len(hist_df) > 0 and n_item_rows > 0:
        art_idx = hist_df["article_idx"].drop_nulls().cast(pl.Int64).to_numpy()
        valid = (art_idx >= 0) & (art_idx < n_item_rows)
        np.add.at(counts, art_idx[valid], 1.0)

    probs = np.maximum(counts + smoothing, 0.0) ** power
    total = float(np.sum(probs))
    if total <= 0.0:
        probs = np.full(n_item_rows, 1.0 / max(n_item_rows, 1), dtype=np.float64)
    else:
        probs = probs / total

    log_q_np = np.log(np.clip(probs, 1e-12, None)).astype(np.float32)
    return torch.from_numpy(log_q_np).to(device=device, dtype=torch.float32)


def get_split_dframes(split: str):
    vocab = data_api.load_vocab()
    hist_df = data_api.load_history(split)
    user_feat_df = data_api.load_user_features(split)
    item_feat_df = data_api.load_item_features(split)
    seqs_df = data_api.load_user_sequences(split)
    return vocab, hist_df, user_feat_df, item_feat_df, seqs_df


def get_item_feat_cardinalities(item_feat_df: pl.DataFrame, vocab: dict):
    item_code_cols = [c for c in item_feat_df.columns if c.endswith("_code")]
    item_feat_cardinalities: list[int] = []
    for col in item_code_cols:
        max_code = int(item_feat_df[col].drop_nulls().max()) if len(item_feat_df) > 0 else 0
        max_code = max(max_code, 0)
        if col in vocab:
            card = max(int(vocab[col]), max_code + 1)
        else:
            card = max_code + 1
        item_feat_cardinalities.append(card)
    return item_code_cols, item_feat_cardinalities


def resolve_age_buckets(user_feat_df: pl.DataFrame, min_buckets: int = 6) -> tuple[str | None, int]:
    age_col = next((c for c in user_feat_df.columns if "age" in c and c.endswith("_code")), None)
    if age_col is not None and len(user_feat_df) > 0:
        raw_max = user_feat_df[age_col].drop_nulls().max()
        max_age_code = max(int(raw_max), 0) if raw_max is not None else 0
    else:
        max_age_code = 0
    age_buckets = max(min_buckets, max_age_code + 1)
    return age_col, age_buckets


def get_model_init_params(
    vocab: dict,
    item_feat_cardinalities: list[int],
    price_bucket_card: int,
    age_buckets: int,
    user_feat_df: pl.DataFrame,
) -> dict:
    raw_club_max = (
        user_feat_df["club_member_status_code"].drop_nulls().max()
        if "club_member_status_code" in user_feat_df.columns and len(user_feat_df) > 0
        else 0
    )
    club_max = max(int(raw_club_max), 0) if raw_club_max is not None else 0
    return {
        "n_customers": int(vocab["customer_idx"]),
        "n_items": int(vocab["article_idx"]),
        "item_feat_cardinalities": item_feat_cardinalities,
        "price_bucket_cardinality": price_bucket_card,
        "n_age_buckets": age_buckets,
        "n_club_buckets": club_max + 1,
    }


def prepare_retrieval_artifacts(
    split: str,
    seq_len: int = 50,
    n_price_bins: int = 7,
    device: str | torch.device = "cpu",
    log_q_smoothing: float = 1.0,
    log_q_power: float = 1.0,
) -> dict:
    """Load split tables and build lookup arrays, log_q, and TwoTower init kwargs."""
    vocab, hist_df, user_feat_df, item_feat_df, seqs_df = get_split_dframes(split)
    item_code_cols, item_feat_cardinalities = get_item_feat_cardinalities(item_feat_df, vocab)
    age_col, age_buckets = resolve_age_buckets(user_feat_df, min_buckets=6)

    seq_lookup, age_lookup, club_lookup, feat_lookup = build_lookup_tables(
        user_feat_df=user_feat_df,
        item_feat_df=item_feat_df,
        seqs_df=seqs_df,
        item_code_cols=item_code_cols,
        seq_len=seq_len,
        age_col=age_col or "age_bucket",
    )

    n_item_rows = max(int(vocab["article_idx"]), feat_lookup.shape[0])
    price_bucket_card = 1 + n_price_bins
    price_bucket_lookup = build_price_bucket_lookup(
        hist_df=hist_df,
        n_item_rows=n_item_rows,
        n_bins=n_price_bins,
    )

    log_q = build_log_q(
        hist_df=hist_df,
        n_item_rows=n_item_rows,
        device=device,
        smoothing=log_q_smoothing,
        power=log_q_power,
    )

    model_kwargs = get_model_init_params(
        vocab=vocab,
        item_feat_cardinalities=item_feat_cardinalities,
        price_bucket_card=price_bucket_card,
        age_buckets=age_buckets,
        user_feat_df=user_feat_df,
    )

    return {
        "vocab": vocab,
        "hist_df": hist_df,
        "user_feat_df": user_feat_df,
        "item_feat_df": item_feat_df,
        "seqs_df": seqs_df,
        "item_code_cols": item_code_cols,
        "seq_lookup": seq_lookup,
        "age_lookup": age_lookup,
        "club_lookup": club_lookup,
        "feat_lookup": feat_lookup,
        "price_bucket_lookup": price_bucket_lookup,
        "log_q": log_q,
        "model_kwargs": model_kwargs,
    }