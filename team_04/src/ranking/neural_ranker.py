"""PyTorch Stage-2 Neural Reranker (DIN-style Target Attention + DCNv2).

Architecture overview:
  1. Learned embeddings (padding_idx=0) for article_idx and all 15 categorical features.
  2. TargetAttention (DIN-style): attends over the user's last-50 purchased articles
     conditioned on the candidate article embedding + recency positions.
     Cold users (all-zero sequence) cleanly produce an exact zero vector.
  3. CrossNetV2 + Deep MLP over the normalized concatenation of embeddings, sequence
     representation, and scaled numerical/interaction features.
  4. Trained with either ListNet (per-user listwise loss, primary) or BCE (pointwise ablation).
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERICAL_COLS,
    categorical_cardinalities,
)
from .io import rank_predictions
from .neural_dataset import (
    NumericalScaler,
    PreparedNeuralData,
    UserSequenceTable,
    iter_group_batches,
    iter_row_batches,
    prepare_neural_data,
)

SUPPORTED_LOSSES = ("listnet", "bce")

DEFAULT_NEURAL_PARAMS: dict[str, Any] = {
    "architecture": "din_dcnv2",
    "loss": "listnet",
    "seq_len": 50,
    "item_emb_dim": 32,
    "cat_emb_dim": 8,
    "cross_layers": 2,
    "hidden_dims": [128, 64],
    "dropout": 0.2,
    "users_per_batch": 64,
    "batch_size": 2048,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 10,
    "patience": 3,
    "grad_clip": 5.0,
    "pos_weight_cap": 20.0,
}


def _resolve_device(device: str | None) -> torch.device:
    if device is not None and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TargetAttention(nn.Module):
    """DIN-style target-item attention over a user's padded purchase sequence."""

    def __init__(self, emb_dim: int, max_seq_len: int):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.max_seq_len = int(max_seq_len)
        self.pos_emb = nn.Embedding(self.max_seq_len, self.emb_dim)

        attn_hidden = max(16, self.emb_dim)
        self.attn_mlp = nn.Sequential(
            nn.Linear(self.emb_dim * 4, attn_hidden),
            nn.GELU(),
            nn.Linear(attn_hidden, 1),
        )

    def forward(
        self,
        target_emb: torch.Tensor,
        seq_emb: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend over history items; returns (pooled_vec [B, D], similarity [B, 1])."""
        seq_len = seq_emb.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds configured max_seq_len={self.max_seq_len}"
            )

        # Left-padded sequence has most recent item at the right end.
        start_pos = self.max_seq_len - seq_len
        pos_ids = torch.arange(start_pos, self.max_seq_len, device=seq_emb.device)
        pos_vecs = self.pos_emb(pos_ids).unsqueeze(0)

        mask_float = seq_mask.unsqueeze(-1).float()
        hist = (seq_emb + pos_vecs) * mask_float

        target_expanded = target_emb.unsqueeze(1).expand_as(hist)
        interaction = torch.cat(
            [hist, target_expanded, hist * target_expanded, hist - target_expanded],
            dim=-1,
        )
        attn_logits = self.attn_mlp(interaction).squeeze(-1)

        # Mask padding positions before softmax, then zero out padding weights so cold
        # users (all positions masked) produce exact zeros with no NaNs.
        attn_logits = attn_logits.masked_fill(~seq_mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1) * seq_mask.float()

        pooled = (attn_weights.unsqueeze(-1) * hist).sum(dim=1)
        similarity = (pooled * target_emb).sum(dim=-1, keepdim=True) / math.sqrt(self.emb_dim)
        return pooled, similarity


class CrossNetV2(nn.Module):
    """Explicit bounded-degree feature crossing network (DCNv2)."""

    def __init__(self, in_dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_layers)])
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class DINDCNNet(nn.Module):
    """Combined DIN target-attention + DCNv2 + MLP reranking network."""

    def __init__(
        self,
        n_articles: int,
        cat_cardinalities: Sequence[int],
        n_numerical: int,
        seq_len: int = 50,
        item_emb_dim: int = 32,
        cat_emb_dim: int = 8,
        cross_layers: int = 2,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.article_emb = nn.Embedding(int(n_articles), int(item_emb_dim), padding_idx=0)
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(int(card), int(cat_emb_dim), padding_idx=0) for card in cat_cardinalities]
        )
        self.target_attention = TargetAttention(item_emb_dim, max_seq_len=seq_len)

        total_in_dim = (
            item_emb_dim                      # candidate article embedding
            + item_emb_dim                    # attention-pooled user sequence
            + 1                               # sequence-candidate dot similarity
            + len(cat_cardinalities) * cat_emb_dim
            + int(n_numerical)
        )
        self.input_norm = nn.LayerNorm(total_in_dim)
        self.cross_net = CrossNetV2(total_in_dim, num_layers=int(cross_layers))

        mlp_layers: list[nn.Module] = []
        prev_dim = total_in_dim
        for hidden_dim in hidden_dims:
            mlp_layers.append(nn.Linear(prev_dim, int(hidden_dim)))
            mlp_layers.append(nn.LayerNorm(int(hidden_dim)))
            mlp_layers.append(nn.GELU())
            if dropout > 0.0:
                mlp_layers.append(nn.Dropout(float(dropout)))
            prev_dim = int(hidden_dim)
        self.deep_mlp = nn.Sequential(*mlp_layers)

        head_in_dim = total_in_dim + prev_dim
        self.head = nn.Linear(head_in_dim, 1)

    def forward(
        self,
        article_ids: torch.Tensor,
        seq_ids: torch.Tensor,
        cat_features: torch.Tensor,
        num_features: torch.Tensor,
    ) -> torch.Tensor:
        target_vec = self.article_emb(article_ids)
        seq_vecs = self.article_emb(seq_ids)
        seq_mask = seq_ids != 0
        seq_pooled, seq_sim = self.target_attention(target_vec, seq_vecs, seq_mask)

        cat_vecs = [emb(cat_features[:, i]) for i, emb in enumerate(self.cat_embs)]
        parts = [target_vec, seq_pooled, seq_sim, *cat_vecs, num_features]
        x = self.input_norm(torch.cat(parts, dim=-1))

        cross_out = self.cross_net(x)
        deep_out = self.deep_mlp(x)
        combined = torch.cat([cross_out, deep_out], dim=-1)
        return self.head(combined).squeeze(-1)


def compute_listnet_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    group_sizes: Sequence[int],
) -> torch.Tensor:
    """Per-user listwise cross-entropy loss over variable-length candidate lists."""
    losses: list[torch.Tensor] = []
    offset = 0
    for size in group_sizes:
        end = offset + int(size)
        group_logits = logits[offset:end]
        group_labels = labels[offset:end]
        offset = end

        pos_sum = group_labels.sum()
        if size <= 1 or pos_sum <= 0.0:
            continue

        target_probs = group_labels / pos_sum
        log_probs = F.log_softmax(group_logits, dim=0)
        losses.append(-(target_probs * log_probs).sum())

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def compute_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pointwise binary cross-entropy with optional positive class weighting."""
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def mean_ap_at_k(
    scores: np.ndarray,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    k: int = 12,
) -> float:
    """Compute MAP@K across contiguous user groups (matches src.evaluation.metrics)."""
    if group_sizes.size == 0:
        return 0.0

    ap_values: list[float] = []
    offset = 0
    for size in group_sizes:
        end = offset + int(size)
        g_scores = scores[offset:end]
        g_labels = labels[offset:end]
        offset = end

        n_pos = int((g_labels > 0.5).sum())
        if n_pos == 0:
            ap_values.append(0.0)
            continue

        # Sort descending by predicted score (stable tie-breaking preserves candidate order).
        order = np.argsort(-g_scores, kind="mergesort")[:k]
        hits = 0
        precision_sum = 0.0
        for rank_idx, item_pos in enumerate(order, start=1):
            if g_labels[item_pos] > 0.5:
                hits += 1
                precision_sum += hits / rank_idx
        ap_values.append(precision_sum / min(n_pos, k))

    return float(np.mean(ap_values))


def _slice_to_tensors(
    data: PreparedNeuralData,
    row_indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Slice one minibatch from PreparedNeuralData and move tensors to `device`."""
    article_t = torch.from_numpy(data.article_ids[row_indices]).to(device=device, dtype=torch.long)

    seq_rows = data.seq_row_idx[row_indices]
    seq_np = data.seq_table.sequences[seq_rows]
    seq_t = torch.from_numpy(seq_np).to(device=device, dtype=torch.long)

    cat_t = torch.from_numpy(data.cat_features[row_indices]).to(device=device, dtype=torch.long)
    num_t = torch.from_numpy(data.num_features[row_indices]).to(device=device, dtype=torch.float32)

    label_t = None
    if data.labels is not None:
        label_t = torch.from_numpy(data.labels[row_indices]).to(device=device, dtype=torch.float32)

    return article_t, seq_t, cat_t, num_t, label_t


class NeuralReranker:
    """High-level wrapper for training, evaluating, saving, and loading DINDCNNet."""

    def __init__(
        self,
        vocab: dict[str, int],
        params: dict[str, Any] | None = None,
        feature_cols: Sequence[str] = FEATURE_COLS,
        categorical_cols: Sequence[str] = CATEGORICAL_COLS,
        seed: int = 42,
        device: str | None = "auto",
    ):
        merged = dict(DEFAULT_NEURAL_PARAMS)
        if params:
            merged.update(params)

        loss_name = str(merged["loss"])
        if loss_name not in SUPPORTED_LOSSES:
            raise ValueError(f"unsupported neural loss {loss_name!r}; choose from {SUPPORTED_LOSSES}")

        self.vocab = {str(k): int(v) for k, v in vocab.items()}
        self.params = merged
        self.feature_cols = tuple(feature_cols)
        self.categorical_cols = tuple(col for col in categorical_cols if col in self.feature_cols)
        self.numerical_cols = tuple(col for col in self.feature_cols if col not in self.categorical_cols)
        self.seed = int(seed)
        self.device = _resolve_device(device)

        self.scaler = NumericalScaler()
        self.model: DINDCNNet | None = None
        self.best_epoch: int | None = None
        self.train_summary: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        vocab: dict[str, int],
        loss: str | None = None,
        feature_cols: Sequence[str] = FEATURE_COLS,
        categorical_cols: Sequence[str] = CATEGORICAL_COLS,
        device: str | None = "auto",
    ) -> NeuralReranker:
        """Create a NeuralReranker from the loaded configs/ranking.yaml dictionary."""
        neural_params = dict(cfg.get("neural", {}))
        if "seq_len" not in neural_params:
            neural_params["seq_len"] = int(cfg.get("features", {}).get("seq_len", 50))
        if loss is not None:
            neural_params["loss"] = loss
        seed = int(cfg.get("seed", 42))
        return cls(
            vocab=vocab,
            params=neural_params,
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            seed=seed,
            device=device,
        )

    @property
    def loss_name(self) -> str:
        return str(self.params["loss"])

    def _require_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("model is not fitted yet; call fit() or load() first")

    def _build_model(self, seq_len: int) -> DINDCNNet:
        all_cards = categorical_cardinalities(self.vocab)
        cat_cards = [all_cards[col] for col in self.categorical_cols]

        model = DINDCNNet(
            n_articles=int(self.vocab["article_idx"]),
            cat_cardinalities=cat_cards,
            n_numerical=len(self.numerical_cols),
            seq_len=seq_len,
            item_emb_dim=int(self.params["item_emb_dim"]),
            cat_emb_dim=int(self.params["cat_emb_dim"]),
            cross_layers=int(self.params["cross_layers"]),
            hidden_dims=[int(h) for h in self.params["hidden_dims"]],
            dropout=float(self.params["dropout"]),
        )
        return model.to(self.device)

    def _compute_pos_weight(self, labels: np.ndarray) -> torch.Tensor:
        n_pos = float((labels > 0.5).sum())
        n_neg = float((labels <= 0.5).sum())
        ratio = n_neg / max(n_pos, 1.0)
        cap = float(self.params.get("pos_weight_cap", 20.0))
        clamped = min(max(ratio, 1.0), cap)
        return torch.tensor(clamped, dtype=torch.float32, device=self.device)

    def _train_one_epoch(
        self,
        train_data: PreparedNeuralData,
        optimizer: torch.optim.Optimizer,
        rng: np.random.Generator,
        pos_weight: torch.Tensor | None,
    ) -> float:
        assert self.model is not None
        self.model.train()
        grad_clip = float(self.params.get("grad_clip", 5.0))

        total_loss = 0.0
        n_batches = 0

        if self.loss_name == "listnet":
            assert train_data.group_sizes is not None
            users_per_batch = int(self.params["users_per_batch"])
            batches = iter_group_batches(
                train_data.group_sizes, users_per_batch, shuffle=True, rng=rng
            )
            for row_idx, batch_groups in batches:
                article_t, seq_t, cat_t, num_t, label_t = _slice_to_tensors(
                    train_data, row_idx, self.device
                )
                assert label_t is not None
                optimizer.zero_grad()
                logits = self.model(article_t, seq_t, cat_t, num_t)
                loss = compute_listnet_loss(logits, label_t, batch_groups)
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1
        else:
            batch_size = int(self.params["batch_size"])
            for row_idx in iter_row_batches(train_data.n_rows, batch_size, shuffle=True, rng=rng):
                article_t, seq_t, cat_t, num_t, label_t = _slice_to_tensors(
                    train_data, row_idx, self.device
                )
                assert label_t is not None
                optimizer.zero_grad()
                logits = self.model(article_t, seq_t, cat_t, num_t)
                loss = compute_bce_loss(logits, label_t, pos_weight=pos_weight)
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def _evaluate_prepared(
        self,
        val_data: PreparedNeuralData,
        pos_weight: torch.Tensor | None,
    ) -> tuple[float, float]:
        """Compute (val_loss, val_map@12) without gradient tracking."""
        assert self.model is not None
        assert val_data.labels is not None and val_data.group_sizes is not None

        self.model.eval()
        all_scores = np.empty(val_data.n_rows, dtype=np.float32)
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            if self.loss_name == "listnet":
                users_per_batch = int(self.params["users_per_batch"])
                for row_idx, batch_groups in iter_group_batches(
                    val_data.group_sizes, users_per_batch, shuffle=False
                ):
                    article_t, seq_t, cat_t, num_t, label_t = _slice_to_tensors(
                        val_data, row_idx, self.device
                    )
                    assert label_t is not None
                    logits = self.model(article_t, seq_t, cat_t, num_t)
                    loss = compute_listnet_loss(logits, label_t, batch_groups)
                    all_scores[row_idx] = logits.detach().cpu().numpy().astype(np.float32)
                    total_loss += float(loss.item())
                    n_batches += 1
            else:
                batch_size = int(self.params["batch_size"])
                for row_idx in iter_row_batches(val_data.n_rows, batch_size, shuffle=False):
                    article_t, seq_t, cat_t, num_t, label_t = _slice_to_tensors(
                        val_data, row_idx, self.device
                    )
                    assert label_t is not None
                    logits = self.model(article_t, seq_t, cat_t, num_t)
                    loss = compute_bce_loss(logits, label_t, pos_weight=pos_weight)
                    all_scores[row_idx] = logits.detach().cpu().numpy().astype(np.float32)
                    total_loss += float(loss.item())
                    n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        val_map = mean_ap_at_k(all_scores, val_data.labels, val_data.group_sizes, k=12)
        return avg_loss, val_map

    def fit(
        self,
        train_frame: pl.DataFrame,
        train_seqs: UserSequenceTable | None = None,
        val_frame: pl.DataFrame | None = None,
        val_seqs: UserSequenceTable | None = None,
    ) -> dict[str, Any]:
        """Fit the numerical scaler and train DINDCNNet with optional early stopping."""
        if train_frame.height == 0:
            raise ValueError("train_frame is empty")

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        cfg_seq_len = int(self.params["seq_len"])
        t_seqs = train_seqs if train_seqs is not None else UserSequenceTable.empty(cfg_seq_len)
        max_seq_len = max(cfg_seq_len, t_seqs.seq_len)

        # Fit numerical scaler strictly on train_frame (zero leakage from val/test).
        raw_train_num = train_frame.select(list(self.numerical_cols)).to_numpy()
        self.scaler.fit(raw_train_num)

        train_data = prepare_neural_data(
            train_frame,
            scaler=self.scaler,
            seq_table=t_seqs,
            categorical_cols=self.categorical_cols,
            numerical_cols=self.numerical_cols,
            include_labels=True,
            include_groups=(self.loss_name == "listnet"),
        )

        has_val = val_frame is not None and val_frame.height > 0
        val_data: PreparedNeuralData | None = None
        if has_val:
            assert val_frame is not None
            v_seqs = val_seqs if val_seqs is not None else UserSequenceTable.empty(max_seq_len)
            max_seq_len = max(max_seq_len, v_seqs.seq_len)
            val_data = prepare_neural_data(
                val_frame,
                scaler=self.scaler,
                seq_table=v_seqs,
                categorical_cols=self.categorical_cols,
                numerical_cols=self.numerical_cols,
                include_labels=True,
                include_groups=True,
            )

        self.params["seq_len"] = max_seq_len
        self.model = self._build_model(seq_len=max_seq_len)

        assert train_data.labels is not None
        pos_weight = self._compute_pos_weight(train_data.labels) if self.loss_name == "bce" else None

        epochs = int(self.params["epochs"])
        patience = int(self.params.get("patience", 3))
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        val_has_pos = bool(val_data is not None and val_data.labels is not None and (val_data.labels > 0.5).any())
        best_score = -math.inf
        best_loss = math.inf
        best_epoch = 1
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            train_loss = self._train_one_epoch(train_data, optimizer, rng, pos_weight)
            scheduler.step()

            record: dict[str, float] = {"epoch": float(epoch), "train_loss": float(train_loss)}
            if val_data is not None:
                val_loss, val_map = self._evaluate_prepared(val_data, pos_weight)
                record["val_loss"] = float(val_loss)
                record["val_map@12"] = float(val_map)

                improved = False
                if val_has_pos:
                    if val_map > best_score + 1e-6:
                        improved = True
                    elif abs(val_map - best_score) <= 1e-6 and val_loss < best_loss - 1e-6:
                        improved = True
                elif val_loss < best_loss - 1e-6:
                    improved = True

                if improved:
                    best_score = val_map
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1

            history.append(record)
            if val_data is not None and patience > 0 and stale_epochs >= patience:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.best_epoch = best_epoch
        else:
            self.best_epoch = len(history)

        self.train_summary = {
            "architecture": str(self.params["architecture"]),
            "loss": self.loss_name,
            "device": str(self.device),
            "best_epoch": self.best_epoch,
            "epochs_run": len(history),
            "n_train_rows": int(train_frame.height),
            "n_val_rows": int(val_frame.height) if has_val and val_frame is not None else 0,
            "n_features": len(self.feature_cols),
            "history": history,
        }
        return dict(self.train_summary)

    def predict_scores(
        self,
        frame: pl.DataFrame,
        seq_table: UserSequenceTable | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Predict scalar ranking scores for every row in `frame`."""
        self._require_fitted()
        assert self.model is not None

        if frame.height == 0:
            return np.zeros(0, dtype=np.float32)

        step = int(batch_size) if batch_size is not None else int(self.params["batch_size"])
        if step < 1:
            raise ValueError(f"batch_size must be >= 1, got {step}")

        seqs = seq_table if seq_table is not None else UserSequenceTable.empty(int(self.params["seq_len"]))
        data = prepare_neural_data(
            frame,
            scaler=self.scaler,
            seq_table=seqs,
            categorical_cols=self.categorical_cols,
            numerical_cols=self.numerical_cols,
            include_labels=False,
            include_groups=False,
        )

        self.model.eval()
        scores = np.empty(data.n_rows, dtype=np.float32)
        with torch.no_grad():
            for row_idx in iter_row_batches(data.n_rows, step, shuffle=False):
                article_t, seq_t, cat_t, num_t, _ = _slice_to_tensors(data, row_idx, self.device)
                logits = self.model(article_t, seq_t, cat_t, num_t)
                scores[row_idx] = logits.detach().cpu().numpy().astype(np.float32)
        return scores

    def score_frame(
        self,
        frame: pl.DataFrame,
        seq_table: UserSequenceTable | None = None,
        batch_size: int | None = None,
    ) -> pl.DataFrame:
        """Return DataFrame of (customer_idx, article_idx, score)."""
        scores = self.predict_scores(frame, seq_table=seq_table, batch_size=batch_size)
        return pl.DataFrame(
            {
                "customer_idx": frame["customer_idx"].cast(pl.Int32),
                "article_idx": frame["article_idx"].cast(pl.Int32),
                "score": pl.Series("score", scores, dtype=pl.Float32),
            }
        )

    def predict_top_k(
        self,
        frame: pl.DataFrame,
        seq_table: UserSequenceTable | None = None,
        top_k: int = 12,
        batch_size: int | None = None,
    ) -> pl.DataFrame:
        """Score candidates and rank top-K per user in the Evaluation Parquet schema."""
        scored = self.score_frame(frame, seq_table=seq_table, batch_size=batch_size)
        return rank_predictions(scored, top_k=top_k, score_col="score")

    def save(self, directory: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save weights (`model.pt`) and scaler/config metadata (`metadata.json`)."""
        self._require_fitted()
        assert self.model is not None

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        weights_path = out_dir / "model.pt"
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(cpu_state, weights_path)

        payload: dict[str, Any] = {
            "model_type": "neural",
            "params": self.params,
            "vocab": self.vocab,
            "feature_cols": list(self.feature_cols),
            "categorical_cols": list(self.categorical_cols),
            "numerical_cols": list(self.numerical_cols),
            "scaler": self.scaler.to_dict(),
            "seed": self.seed,
            "best_epoch": self.best_epoch,
            "train_summary": self.train_summary,
        }
        if metadata:
            payload["metadata"] = metadata

        meta_path = out_dir / "metadata.json"
        meta_path.write_text(json.dumps(payload, indent=2))
        return out_dir

    @classmethod
    def load(cls, directory: str | Path, device: str | None = "auto") -> NeuralReranker:
        """Load a saved NeuralReranker checkpoint from `directory`."""
        in_dir = Path(directory)
        payload = json.loads((in_dir / "metadata.json").read_text())

        ranker = cls(
            vocab=payload["vocab"],
            params=payload["params"],
            feature_cols=payload["feature_cols"],
            categorical_cols=payload["categorical_cols"],
            seed=payload["seed"],
            device=device,
        )
        ranker.scaler = NumericalScaler.from_dict(payload["scaler"])
        ranker.model = ranker._build_model(seq_len=int(ranker.params["seq_len"]))

        state = torch.load(in_dir / "model.pt", map_location=ranker.device, weights_only=True)
        ranker.model.load_state_dict(state)
        ranker.model.eval()

        ranker.best_epoch = payload.get("best_epoch")
        ranker.train_summary = payload.get("train_summary", {})
        return ranker
