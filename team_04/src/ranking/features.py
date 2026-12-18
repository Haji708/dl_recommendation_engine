"""Leakage-free ranking feature pipeline shared by LightGBM and the Neural Reranker.

Given candidate pairs (customer_idx, article_idx, retrieval_rank, retrieval_score)
for a split S, `build_ranking_frame` joins:
  1. Per-user retrieval distribution features (rank, reciprocal rank, z-score, gap to max)
  2. Static + pre-cutoff user features (`api.load_user_features(S)`)
  3. Static + pre-cutoff item features + sales momentum (`api.load_item_features(S)`)
  4. User x Item repurchase and category affinity features strictly from `api.load_history(S)`

Output column guarantees:
  - CATEGORICAL_COLS: Int32 (0 = padding/unknown, aligned with vocab.json)
  - NUMERICAL_COLS:   Float32 (guaranteed finite, zero nulls)
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from src.data import api
from src.data.config import collect

from .io import PAD, normalize_candidates

ID_COLS: tuple[str, ...] = ("customer_idx", "article_idx")
GROUP_COL = "customer_idx"
LABEL_COL = "label"

ITEM_CAT_COLS: tuple[str, ...] = (
    "product_type_no_code",
    "product_group_name_code",
    "graphical_appearance_no_code",
    "colour_group_code_code",
    "perceived_colour_value_id_code",
    "perceived_colour_master_id_code",
    "department_no_code",
    "index_code_code",
    "index_group_no_code",
    "section_no_code",
    "garment_group_no_code",
)

USER_CAT_COLS: tuple[str, ...] = (
    "age_bucket",
    "club_member_status_code",
    "fashion_news_frequency_code",
    "fav_index_group_no_code",
)

CATEGORICAL_COLS: tuple[str, ...] = ITEM_CAT_COLS + USER_CAT_COLS

RETRIEVAL_NUM_COLS: tuple[str, ...] = (
    "retrieval_rank",
    "retrieval_rr",
    "retrieval_pct_rank",
    "retrieval_score",
    "retrieval_score_diff_max",
    "retrieval_score_z",
)

USER_NUM_COLS: tuple[str, ...] = (
    "age",
    "FN",
    "Active",
    "n_purchases",
    "n_purchases_4w",
    "n_distinct_articles",
    "user_mean_price",
    "online_ratio",
    "days_since_last_purchase",
    "is_cold_user",
    "log_n_purchases",
    "user_recent_activity_ratio",
    "user_repeat_rate",
)

ITEM_NUM_COLS: tuple[str, ...] = (
    "sales_1w",
    "sales_4w",
    "sales_hist",
    "buyers_4w",
    "item_mean_price",
    "days_since_first_sale",
    "days_since_last_sale",
    "is_cold_item",
    "log_sales_1w",
    "log_sales_4w",
    "log_sales_hist",
    "sales_1w_to_4w_ratio",
    "sales_4w_to_hist_ratio",
    "sales_per_buyer_4w",
)

INTERACTION_NUM_COLS: tuple[str, ...] = (
    "user_item_purchase_count",
    "user_item_purchase_count_4w",
    "user_bought_item_before",
    "days_since_user_bought_item",
    "user_product_type_count",
    "user_product_type_ratio",
    "user_dept_count",
    "user_dept_ratio",
    "user_colour_count",
    "user_colour_ratio",
    "user_garment_group_count",
    "user_garment_group_ratio",
    "matches_fav_index_group",
    "price_diff",
    "price_ratio",
    "is_cold_user_and_popular_item",
)

NUMERICAL_COLS: tuple[str, ...] = (
    RETRIEVAL_NUM_COLS + USER_NUM_COLS + ITEM_NUM_COLS + INTERACTION_NUM_COLS
)

FEATURE_COLS: tuple[str, ...] = CATEGORICAL_COLS + NUMERICAL_COLS

# Named feature subsets for controlled Stage-2 ablations in the report.
FEATURE_SETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "full": (CATEGORICAL_COLS, NUMERICAL_COLS),
    "no_interactions": (
        CATEGORICAL_COLS,
        RETRIEVAL_NUM_COLS + USER_NUM_COLS + ITEM_NUM_COLS,
    ),
    "no_retrieval": (
        CATEGORICAL_COLS,
        USER_NUM_COLS + ITEM_NUM_COLS + INTERACTION_NUM_COLS,
    ),
    "retrieval_only": ((), RETRIEVAL_NUM_COLS),
}


def get_feature_columns(feature_set: str = "full") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (feature_cols, categorical_cols) for a named feature ablation set."""
    if feature_set not in FEATURE_SETS:
        known = ", ".join(sorted(FEATURE_SETS))
        raise ValueError(f"unknown feature_set {feature_set!r}; choose from: {known}")
    cat_cols, num_cols = FEATURE_SETS[feature_set]
    return cat_cols + num_cols, cat_cols

# Taxonomy columns used to compute per-user category purchase affinities.
_AFFINITY_SPEC: tuple[tuple[str, str], ...] = (
    ("product_type_no_code", "user_product_type"),
    ("department_no_code", "user_dept"),
    ("colour_group_code_code", "user_colour"),
    ("garment_group_no_code", "user_garment_group"),
)

# Default fill values after left joins (matches src/data/README.md conventions).
_NUMERICAL_DEFAULTS: dict[str, float] = {
    "age": 0.0,
    "FN": 0.0,
    "Active": 0.0,
    "n_purchases": 0.0,
    "n_purchases_4w": 0.0,
    "n_distinct_articles": 0.0,
    "user_mean_price": 0.0,
    "online_ratio": 0.0,
    "days_since_last_purchase": -1.0,
    "is_cold_user": 1.0,
    "sales_1w": 0.0,
    "sales_4w": 0.0,
    "sales_hist": 0.0,
    "buyers_4w": 0.0,
    "item_mean_price": 0.0,
    "days_since_first_sale": -1.0,
    "days_since_last_sale": -1.0,
    "is_cold_item": 1.0,
    "_u_hist_n": 0.0,
    "user_item_purchase_count": 0.0,
    "user_item_purchase_count_4w": 0.0,
    "days_since_user_bought_item": -1.0,
    "user_product_type_count": 0.0,
    "user_dept_count": 0.0,
    "user_colour_count": 0.0,
    "user_garment_group_count": 0.0,
}


def categorical_cardinalities(vocab: dict[str, int]) -> dict[str, int]:
    """Return nn.Embedding table sizes for every column in CATEGORICAL_COLS.

    Conventions (from src/data/README.md):
      - `age_bucket` takes values 0..5 -> size 6 (0 = unknown age)
      - `fav_index_group_no_code` shares codes with `index_group_no_code`
      - all other `*_code` columns come directly from `vocab.json`
    """
    cards: dict[str, int] = {}
    for col in CATEGORICAL_COLS:
        if col == "age_bucket":
            cards[col] = 6
        elif col == "fav_index_group_no_code":
            cards[col] = int(vocab["index_group_no_code"])
        else:
            cards[col] = int(vocab[col])
    return cards


def _empty_ranking_frame() -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "customer_idx": pl.Int32,
        "article_idx": pl.Int32,
    }
    for col in CATEGORICAL_COLS:
        schema[col] = pl.Int32
    for col in NUMERICAL_COLS:
        schema[col] = pl.Float32
    return pl.DataFrame(schema=schema)


def _ensure_normalized_candidates(
    candidates: pl.DataFrame,
    max_candidates: int | None = None,
) -> pl.DataFrame:
    normalized_cols = {"customer_idx", "article_idx", "retrieval_rank", "retrieval_score"}
    if not normalized_cols.issubset(candidates.columns):
        return normalize_candidates(candidates, max_candidates=max_candidates)

    df = candidates.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col("retrieval_rank").cast(pl.Int32),
        pl.col("retrieval_score").cast(pl.Float32),
    )
    if max_candidates is not None:
        df = df.filter(pl.col("retrieval_rank") <= max_candidates)
    return df.sort(["customer_idx", "retrieval_rank", "article_idx"])


def _add_retrieval_features(cands: pl.DataFrame) -> pl.DataFrame:
    """Compute per-user candidate distribution signals (RR, pct rank, gap to max, z-score)."""
    with_stats = cands.with_columns(
        pl.len().over("customer_idx").cast(pl.Float32).alias("_n_cands"),
        pl.col("retrieval_score").max().over("customer_idx").alias("_score_max"),
        pl.col("retrieval_score").mean().over("customer_idx").alias("_score_mean"),
        pl.col("retrieval_score").std(ddof=0).over("customer_idx").alias("_score_std"),
    )

    rank_f = pl.col("retrieval_rank").cast(pl.Float32)
    z_score = (
        pl.when(pl.col("_score_std") > 1e-6)
        .then((pl.col("retrieval_score") - pl.col("_score_mean")) / pl.col("_score_std"))
        .otherwise(0.0)
        .cast(pl.Float32)
    )

    result = with_stats.with_columns(
        (1.0 / (rank_f + 1.0)).alias("retrieval_rr"),
        (rank_f / pl.col("_n_cands")).alias("retrieval_pct_rank"),
        (pl.col("retrieval_score") - pl.col("_score_max")).alias("retrieval_score_diff_max"),
        z_score.alias("retrieval_score_z"),
    )
    return result.drop("_n_cands", "_score_max", "_score_mean", "_score_std")


def _load_user_and_item_tables(
    cand_users: pl.DataFrame,
    cand_items: pl.DataFrame,
    split: str,
    variant: str | None,
    data_cfg: dict | None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load pre-cutoff user and item feature tables filtered to candidate entities."""
    users_raw = api.load_user_features(split, variant, data_cfg)
    users_raw = users_raw.join(cand_users, on="customer_idx", how="semi")

    items_full = api.load_item_features(split, variant, data_cfg)
    items_raw = items_full.join(cand_items, on="article_idx", how="semi")

    user_select = [pl.col("customer_idx").cast(pl.Int32)]
    for col in USER_CAT_COLS:
        user_select.append(pl.col(col).cast(pl.Int32))
    user_select.extend([
        pl.col("age").cast(pl.Float32),
        pl.col("FN").cast(pl.Float32),
        pl.col("Active").cast(pl.Float32),
        pl.col("n_purchases").cast(pl.Float32),
        pl.col("n_purchases_4w").cast(pl.Float32),
        pl.col("n_distinct_articles").cast(pl.Float32),
        pl.col("mean_price").cast(pl.Float32).alias("user_mean_price"),
        pl.col("online_ratio").cast(pl.Float32),
        pl.col("days_since_last_purchase").cast(pl.Float32),
        pl.col("is_cold_user").cast(pl.Float32),
    ])
    users_feat = users_raw.select(user_select)

    item_select = [pl.col("article_idx").cast(pl.Int32)]
    for col in ITEM_CAT_COLS:
        item_select.append(pl.col(col).cast(pl.Int32))
    item_select.extend([
        pl.col("sales_1w").cast(pl.Float32),
        pl.col("sales_4w").cast(pl.Float32),
        pl.col("sales_hist").cast(pl.Float32),
        pl.col("buyers_4w").cast(pl.Float32),
        pl.col("mean_price").cast(pl.Float32).alias("item_mean_price"),
        pl.col("days_since_first_sale").cast(pl.Float32),
        pl.col("days_since_last_sale").cast(pl.Float32),
        pl.col("is_cold_item").cast(pl.Float32),
    ])
    items_feat = items_raw.select(item_select)

    return users_feat, items_feat, items_full


def _build_history_interactions(
    cands: pl.DataFrame,
    cand_users: pl.DataFrame,
    items_full: pl.DataFrame,
    split: str,
    cutoff: date,
    variant: str | None,
    data_cfg: dict | None,
    history_weeks: int | str | None,
) -> tuple[pl.DataFrame, pl.DataFrame, list[tuple[str, pl.DataFrame]]]:
    """Aggregate pre-cutoff user history into repurchase and taxonomy affinity tables."""
    # Load history lazily and filter to candidate customers before collecting.
    hist_lf = api.load_history(split, variant, data_cfg, history_weeks=history_weeks, lazy=True)
    hist_lf = hist_lf.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        "t_dat",
    )
    hist = collect(hist_lf.join(cand_users.lazy(), on="customer_idx", how="semi"))

    # Total window transactions per user (used as denominator for category affinity ratios).
    user_hist_total = hist.group_by("customer_idx").agg(
        pl.len().cast(pl.Float32).alias("_u_hist_n")
    )

    # Exact (user, item) repurchase counts and recency.
    w4 = cutoff - timedelta(days=28)
    cand_pairs = cands.select("customer_idx", "article_idx")
    hist_cand_pairs = hist.join(cand_pairs, on=["customer_idx", "article_idx"], how="semi")
    days_since_item = (pl.lit(cutoff) - pl.col("t_dat").max()).dt.total_days().cast(pl.Float32)

    user_item_stats = hist_cand_pairs.group_by("customer_idx", "article_idx").agg(
        pl.len().cast(pl.Float32).alias("user_item_purchase_count"),
        (pl.col("t_dat") >= pl.lit(w4)).sum().cast(pl.Float32).alias("user_item_purchase_count_4w"),
        days_since_item.alias("days_since_user_bought_item"),
    )

    # Per-user purchase counts in each product taxonomy column (ignoring padding code 0).
    tax_cols = [col for col, _ in _AFFINITY_SPEC]
    item_tax = items_full.select(
        pl.col("article_idx").cast(pl.Int32),
        *[pl.col(col).cast(pl.Int32) for col in tax_cols],
    )
    hist_tax = hist.select("customer_idx", "article_idx").join(item_tax, on="article_idx", how="left")

    cat_affinity_tables: list[tuple[str, pl.DataFrame]] = []
    for cat_col, prefix in _AFFINITY_SPEC:
        valid_rows = hist_tax.filter(pl.col(cat_col).is_not_null() & (pl.col(cat_col) != PAD))
        counts = valid_rows.group_by("customer_idx", cat_col).agg(
            pl.len().cast(pl.Float32).alias(f"{prefix}_count")
        )
        cat_affinity_tables.append((cat_col, counts))

    return user_hist_total, user_item_stats, cat_affinity_tables


def _fill_missing_defaults(frame: pl.DataFrame) -> pl.DataFrame:
    """Fill nulls produced by left joins with safe, finite defaults."""
    fill_exprs: list[pl.Expr] = []
    for col in CATEGORICAL_COLS:
        fill_exprs.append(pl.col(col).fill_null(0).cast(pl.Int32))
    for col, default_val in _NUMERICAL_DEFAULTS.items():
        fill_exprs.append(pl.col(col).fill_null(default_val).cast(pl.Float32))
    return frame.with_columns(fill_exprs)


def _add_derived_features(frame: pl.DataFrame, price_eps: float) -> pl.DataFrame:
    """Compute log counts, momentum ratios, category affinity shares, and price comparisons."""
    # 1. User activity ratios.
    user_repeat = (1.0 - pl.col("n_distinct_articles") / (pl.col("n_purchases") + 1.0)).clip(0.0, 1.0)
    frame = frame.with_columns(
        pl.col("retrieval_rank").cast(pl.Float32),
        pl.col("n_purchases").log1p().cast(pl.Float32).alias("log_n_purchases"),
        (pl.col("n_purchases_4w") / (pl.col("n_purchases") + 1.0)).cast(pl.Float32).alias("user_recent_activity_ratio"),
        user_repeat.cast(pl.Float32).alias("user_repeat_rate"),
    )

    # 2. Item popularity and momentum ratios.
    frame = frame.with_columns(
        pl.col("sales_1w").log1p().cast(pl.Float32).alias("log_sales_1w"),
        pl.col("sales_4w").log1p().cast(pl.Float32).alias("log_sales_4w"),
        pl.col("sales_hist").log1p().cast(pl.Float32).alias("log_sales_hist"),
        (pl.col("sales_1w") / (pl.col("sales_4w") + 1.0)).cast(pl.Float32).alias("sales_1w_to_4w_ratio"),
        (pl.col("sales_4w") / (pl.col("sales_hist") + 1.0)).cast(pl.Float32).alias("sales_4w_to_hist_ratio"),
        (pl.col("sales_4w") / (pl.col("buyers_4w") + 1.0)).cast(pl.Float32).alias("sales_per_buyer_4w"),
    )

    # 3. User x Item repurchase and category affinity ratios.
    ratio_exprs: list[pl.Expr] = []
    for _, prefix in _AFFINITY_SPEC:
        ratio = (
            pl.when(pl.col("_u_hist_n") > 0.0)
            .then(pl.col(f"{prefix}_count") / pl.col("_u_hist_n"))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias(f"{prefix}_ratio")
        )
        ratio_exprs.append(ratio)

    fav_match = (
        (pl.col("fav_index_group_no_code") > 0)
        & (pl.col("fav_index_group_no_code") == pl.col("index_group_no_code"))
    )
    frame = frame.with_columns(
        (pl.col("user_item_purchase_count") > 0.0).cast(pl.Float32).alias("user_bought_item_before"),
        *ratio_exprs,
        fav_match.cast(pl.Float32).alias("matches_fav_index_group"),
    )

    # 4. Price comparisons (neutral 0.0 diff / 1.0 ratio for cold users with mean_price == 0).
    has_user_price = (pl.col("is_cold_user") < 0.5) & (pl.col("user_mean_price") > 0.0)
    price_diff = (
        pl.when(has_user_price)
        .then(pl.col("item_mean_price") - pl.col("user_mean_price"))
        .otherwise(0.0)
        .cast(pl.Float32)
    )
    price_ratio = (
        pl.when(has_user_price)
        .then(pl.col("item_mean_price") / (pl.col("user_mean_price") + float(price_eps)))
        .otherwise(1.0)
        .cast(pl.Float32)
    )
    cold_pop = (pl.col("is_cold_user") * pl.col("sales_1w").log1p()).cast(pl.Float32)

    return frame.with_columns(
        price_diff.alias("price_diff"),
        price_ratio.alias("price_ratio"),
        cold_pop.alias("is_cold_user_and_popular_item"),
    )


def build_ranking_frame(
    candidates: pl.DataFrame,
    split: str,
    variant: str | None = None,
    data_cfg: dict | None = None,
    max_candidates: int | None = None,
    history_weeks: int | str | None = "config",
    price_eps: float = 1e-5,
) -> pl.DataFrame:
    """Build the full feature DataFrame for `(customer_idx, article_idx)` candidates of `split`.

    Every feature uses only static metadata or transactions strictly before `get_cutoff(split)`.
    Output is sorted by `(customer_idx, retrieval_rank, article_idx)` so user groups are contiguous.
    """
    cands = _ensure_normalized_candidates(candidates, max_candidates=max_candidates)
    if cands.height == 0:
        return _empty_ranking_frame()

    cutoff = api.get_cutoff(split, data_cfg)
    cands = _add_retrieval_features(cands)

    cand_users = cands.select("customer_idx").unique()
    cand_items = cands.select("article_idx").unique()

    users_feat, items_feat, items_full = _load_user_and_item_tables(
        cand_users, cand_items, split, variant, data_cfg
    )
    user_hist_total, user_item_stats, cat_affinity_tables = _build_history_interactions(
        cands, cand_users, items_full, split, cutoff, variant, data_cfg, history_weeks
    )

    # Join all feature tables onto the candidate pairs.
    frame = cands.join(users_feat, on="customer_idx", how="left")
    frame = frame.join(items_feat, on="article_idx", how="left")
    frame = frame.join(user_hist_total, on="customer_idx", how="left")
    frame = frame.join(user_item_stats, on=["customer_idx", "article_idx"], how="left")
    for cat_col, affinity_df in cat_affinity_tables:
        frame = frame.join(affinity_df, on=["customer_idx", cat_col], how="left")

    frame = _fill_missing_defaults(frame)
    frame = _add_derived_features(frame, price_eps=price_eps)

    # Sort deterministically by user and original rank, then select canonical schema.
    frame = frame.sort(["customer_idx", "retrieval_rank", "article_idx"])
    output_cols: list[pl.Expr] = [
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
    ]
    for col in CATEGORICAL_COLS:
        output_cols.append(pl.col(col).cast(pl.Int32))
    for col in NUMERICAL_COLS:
        output_cols.append(pl.col(col).cast(pl.Float32))
    return frame.select(output_cols)


def attach_labels(
    frame: pl.DataFrame,
    split: str,
    variant: str | None = None,
    data_cfg: dict | None = None,
) -> pl.DataFrame:
    """Attach binary relevance `label` (Int8: 1 if bought in target week else 0)."""
    if frame.height == 0:
        return frame.with_columns(pl.lit(0, dtype=pl.Int8).alias(LABEL_COL))

    target_pairs = api.load_target_pairs(split, variant, data_cfg)
    positives = target_pairs.select(
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
    ).unique()
    positives = positives.with_columns(pl.lit(1, dtype=pl.Int8).alias(LABEL_COL))

    base = frame.drop(LABEL_COL) if LABEL_COL in frame.columns else frame
    labeled = base.join(positives, on=["customer_idx", "article_idx"], how="left")
    return labeled.with_columns(pl.col(LABEL_COL).fill_null(0).cast(pl.Int8))


def _downsample_negatives(
    negatives: pl.DataFrame,
    max_negatives_per_user: int,
    seed: int,
) -> pl.DataFrame:
    """Deterministically keep up to `max_negatives_per_user` negative rows per user."""
    if negatives.height == 0:
        return negatives

    sorted_neg = negatives.sort(["customer_idx", "article_idx"])
    rng = np.random.default_rng(seed)
    rand_scores = pl.Series("_rand", rng.random(sorted_neg.height))

    shuffled = sorted_neg.with_columns(rand_scores).sort(["customer_idx", "_rand", "article_idx"])
    neg_idx = pl.int_range(0, pl.len()).over("customer_idx").alias("_neg_idx")
    sampled = shuffled.with_columns(neg_idx).filter(pl.col("_neg_idx") < max_negatives_per_user)
    return sampled.drop("_rand", "_neg_idx")


def prepare_training_frame(
    frame: pl.DataFrame,
    max_negatives_per_user: int | None = None,
    drop_zero_positive_groups: bool = True,
    seed: int = 42,
) -> pl.DataFrame:
    """Filter zero-positive query groups and optionally downsample negatives per user.

    Never call this on an evaluation split! Eval splits must score every user and
    every candidate without looking at targets.
    """
    if LABEL_COL not in frame.columns:
        raise ValueError(f"training frame must contain {LABEL_COL!r}; call attach_labels() first")
    if max_negatives_per_user is not None and max_negatives_per_user < 1:
        raise ValueError(f"max_negatives_per_user must be >= 1, got {max_negatives_per_user}")

    if frame.height == 0:
        return frame

    out = frame
    if drop_zero_positive_groups:
        has_positive = pl.col(LABEL_COL).sum().over(GROUP_COL) > 0
        out = out.filter(has_positive)
        if out.height == 0:
            return out

    if max_negatives_per_user is not None:
        positives = out.filter(pl.col(LABEL_COL) > 0)
        negatives = out.filter(pl.col(LABEL_COL) == 0)
        negatives = _downsample_negatives(negatives, max_negatives_per_user, seed)
        out = pl.concat([positives, negatives], how="vertical")

    return out.sort(["customer_idx", "retrieval_rank", "article_idx"])


def query_group_sizes(frame: pl.DataFrame, group_col: str = GROUP_COL) -> np.ndarray:
    """Return 1D int32 array of contiguous per-user group sizes (for LightGBM / ListNet).

    Raises ValueError if rows for the same user are not contiguous.
    """
    if frame.height == 0:
        return np.zeros(0, dtype=np.int32)

    users = frame[group_col].to_numpy()
    if users.size == 1:
        return np.array([1], dtype=np.int32)

    boundaries = np.flatnonzero(users[1:] != users[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [users.size]))

    group_ids = users[starts]
    if np.unique(group_ids).size != group_ids.size:
        raise ValueError(
            f"rows are not contiguously grouped by {group_col!r}; sort by {group_col!r} first"
        )
    return (ends - starts).astype(np.int32)
