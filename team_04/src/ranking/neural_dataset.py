"""Data preparation helpers for the PyTorch Neural Reranker.

Includes:
  - NumericalScaler: train-only z-score normalizer with clipping (no leakage)
  - UserSequenceTable: compact per-user padded purchase sequence lookup
  - Row and user-group minibatch iterators for BCE and ListNet training
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from src.data import api

from .features import CATEGORICAL_COLS, LABEL_COL, NUMERICAL_COLS, query_group_sizes


class NumericalScaler:
    """Standardize numerical columns using statistics fit strictly on training data."""

    def __init__(self, clip_value: float = 10.0):
        self.clip_value = float(clip_value)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> NumericalScaler:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("NumericalScaler.fit expects a non-empty 2D array")

        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        # Constant columns stay centered at 0 without dividing by zero.
        std = np.where(std < 1e-6, 1.0, std)

        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("NumericalScaler must be fitted before calling transform()")

        arr = np.asarray(values, dtype=np.float32)
        if arr.shape[0] == 0:
            return np.zeros((0, self.mean.shape[0]), dtype=np.float32)

        scaled = (arr - self.mean) / self.std
        return np.clip(scaled, -self.clip_value, self.clip_value).astype(np.float32, copy=False)

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.std is None:
            raise RuntimeError("NumericalScaler is not fitted")
        return {
            "clip_value": self.clip_value,
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NumericalScaler:
        scaler = cls(clip_value=float(data.get("clip_value", 10.0)))
        scaler.mean = np.asarray(data["mean"], dtype=np.float32)
        scaler.std = np.asarray(data["std"], dtype=np.float32)
        return scaler


class UserSequenceTable:
    """Compact padded purchase-sequence lookup table keyed by customer_idx.

    Row 0 of `sequences` is always an all-zero fallback sequence for cold or unseen
    users. Storing one row per unique user avoids repeating length-50 sequences for
    every candidate article.
    """

    def __init__(self, customer_ids: np.ndarray, sequences: np.ndarray):
        self.customer_ids = np.asarray(customer_ids, dtype=np.int32)
        self.sequences = np.asarray(sequences, dtype=np.int32)
        if self.sequences.ndim != 2 or self.sequences.shape[0] != self.customer_ids.size + 1:
            raise ValueError("sequences must have shape (len(customer_ids) + 1, seq_len)")

    @property
    def seq_len(self) -> int:
        return int(self.sequences.shape[1])

    @classmethod
    def empty(cls, seq_len: int) -> UserSequenceTable:
        """All-zero table for datasets or tests without purchase sequences."""
        zeros = np.zeros((1, int(seq_len)), dtype=np.int32)
        return cls(np.zeros(0, dtype=np.int32), zeros)

    @classmethod
    def from_dataframe(cls, seq_df: pl.DataFrame, seq_len: int) -> UserSequenceTable:
        """Build a sequence table from a DataFrame shaped like api.load_user_sequences()."""
        if seq_df.height == 0:
            return cls.empty(seq_len)

        ordered = seq_df.select(
            pl.col("customer_idx").cast(pl.Int32),
            "seq",
        ).unique("customer_idx", keep="last").sort("customer_idx")

        customer_ids = ordered["customer_idx"].to_numpy().astype(np.int32, copy=False)
        padded = api.pad_sequences(ordered["seq"].to_list(), seq_len=int(seq_len))
        padded = padded.astype(np.int32, copy=False)

        # Prepend row 0 (all zeros) for cold users who have no history row.
        zero_row = np.zeros((1, int(seq_len)), dtype=np.int32)
        sequences = np.vstack([zero_row, padded])
        return cls(customer_ids, sequences)

    @classmethod
    def from_split(
        cls,
        split: str,
        users: Sequence[int] | pl.Series | None = None,
        seq_len: int = 50,
        variant: str | None = None,
        data_cfg: dict | None = None,
    ) -> UserSequenceTable:
        """Load pre-cutoff user purchase sequences for `split` via src.data.api."""
        seqs = api.load_user_sequences(split, variant, data_cfg)
        if users is not None:
            raw_users = users.to_list() if isinstance(users, pl.Series) else list(users)
            wanted = pl.DataFrame(
                {"customer_idx": [int(u) for u in raw_users]},
                schema={"customer_idx": pl.Int32},
            ).unique()
            seqs = seqs.join(wanted, on="customer_idx", how="semi")
        return cls.from_dataframe(seqs, seq_len=seq_len)

    def lookup_row_indices(self, customer_ids: np.ndarray) -> np.ndarray:
        """Map each customer_idx to its row in `self.sequences` (0 if cold/missing)."""
        ids = np.asarray(customer_ids, dtype=np.int32)
        if ids.size == 0 or self.customer_ids.size == 0:
            return np.zeros(ids.size, dtype=np.int32)

        pos = np.searchsorted(self.customer_ids, ids)
        in_bounds = pos < self.customer_ids.size
        safe_pos = np.minimum(pos, self.customer_ids.size - 1)
        matched = in_bounds & (self.customer_ids[safe_pos] == ids)

        # Offset by +1 because row 0 is reserved for cold users.
        return np.where(matched, safe_pos + 1, 0).astype(np.int32)


@dataclass
class PreparedNeuralData:
    """NumPy arrays ready to be sliced into PyTorch minibatches."""

    article_ids: np.ndarray
    cat_features: np.ndarray
    num_features: np.ndarray
    seq_row_idx: np.ndarray
    seq_table: UserSequenceTable
    labels: np.ndarray | None = None
    group_sizes: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return int(self.article_ids.shape[0])


def prepare_neural_data(
    frame: pl.DataFrame,
    scaler: NumericalScaler,
    seq_table: UserSequenceTable,
    categorical_cols: Sequence[str] = CATEGORICAL_COLS,
    numerical_cols: Sequence[str] = NUMERICAL_COLS,
    include_labels: bool = False,
    include_groups: bool = False,
) -> PreparedNeuralData:
    """Extract aligned article IDs, categorical codes, scaled numericals, and sequence indices."""
    required = ["customer_idx", "article_idx", *categorical_cols, *numerical_cols]
    if include_labels:
        required.append(LABEL_COL)

    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")

    if frame.height == 0:
        empty_cat = np.zeros((0, len(categorical_cols)), dtype=np.int64)
        empty_num = np.zeros((0, len(numerical_cols)), dtype=np.float32)
        return PreparedNeuralData(
            article_ids=np.zeros(0, dtype=np.int64),
            cat_features=empty_cat,
            num_features=empty_num,
            seq_row_idx=np.zeros(0, dtype=np.int32),
            seq_table=seq_table,
            labels=np.zeros(0, dtype=np.float32) if include_labels else None,
            group_sizes=np.zeros(0, dtype=np.int32) if include_groups else None,
        )

    customer_ids = frame["customer_idx"].to_numpy().astype(np.int32, copy=False)
    article_ids = frame["article_idx"].to_numpy().astype(np.int64, copy=False)

    if len(categorical_cols) > 0:
        cat_raw = frame.select(list(categorical_cols)).to_numpy()
        cat_features = np.ascontiguousarray(cat_raw, dtype=np.int64)
    else:
        cat_features = np.zeros((frame.height, 0), dtype=np.int64)

    num_raw = frame.select(list(numerical_cols)).to_numpy().astype(np.float32, copy=False)
    num_features = np.ascontiguousarray(scaler.transform(num_raw), dtype=np.float32)

    seq_row_idx = seq_table.lookup_row_indices(customer_ids)

    labels = None
    if include_labels:
        labels = frame[LABEL_COL].to_numpy().astype(np.float32, copy=False)

    groups = None
    if include_groups:
        groups = query_group_sizes(frame)

    return PreparedNeuralData(
        article_ids=article_ids,
        cat_features=cat_features,
        num_features=num_features,
        seq_row_idx=seq_row_idx,
        seq_table=seq_table,
        labels=labels,
        group_sizes=groups,
    )


def iter_row_batches(
    n_rows: int,
    batch_size: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> Iterator[np.ndarray]:
    """Yield 1D row index arrays of up to `batch_size` rows (for BCE or inference)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    indices = np.arange(n_rows, dtype=np.int64)
    if shuffle:
        generator = rng if rng is not None else np.random.default_rng()
        generator.shuffle(indices)

    for start in range(0, n_rows, batch_size):
        yield indices[start : start + batch_size]


def iter_group_batches(
    group_sizes: np.ndarray,
    users_per_batch: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, list[int]]]:
    """Yield (row_indices, batch_group_sizes) keeping each user's candidates together."""
    if users_per_batch < 1:
        raise ValueError(f"users_per_batch must be >= 1, got {users_per_batch}")

    n_groups = int(group_sizes.size)
    if n_groups == 0:
        return

    starts = np.zeros(n_groups, dtype=np.int64)
    if n_groups > 1:
        starts[1:] = np.cumsum(group_sizes[:-1], dtype=np.int64)

    group_order = np.arange(n_groups, dtype=np.int64)
    if shuffle:
        generator = rng if rng is not None else np.random.default_rng()
        generator.shuffle(group_order)

    for batch_start in range(0, n_groups, users_per_batch):
        chosen = group_order[batch_start : batch_start + users_per_batch]
        row_chunks: list[np.ndarray] = []
        batch_sizes: list[int] = []
        for g_idx in chosen:
            offset = int(starts[g_idx])
            size = int(group_sizes[g_idx])
            row_chunks.append(np.arange(offset, offset + size, dtype=np.int64))
            batch_sizes.append(size)
        yield np.concatenate(row_chunks), batch_sizes
