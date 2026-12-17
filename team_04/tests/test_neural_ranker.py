"""Unit and end-to-end tests for the PyTorch DIN+DCNv2 Stage-2 neural reranker.

Run: python -m pytest -q tests/test_neural_ranker.py
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from src.data import api
from src.data.build import run as build_data
from src.ranking import (
    CATEGORICAL_COLS,
    LABEL_COL,
    NUMERICAL_COLS,
    NeuralReranker,
    NumericalScaler,
    TargetAttention,
    UserSequenceTable,
    attach_labels,
    build_ranking_frame,
    check_reranker_splits,
    compute_listnet_loss,
    export_predictions,
    generate_fallback_candidates,
    iter_group_batches,
    iter_row_batches,
    load_config,
    mean_ap_at_k,
    prepare_training_frame,
)
from tests.test_data import COLD_CUST, cid, make_cfg, make_raw


@pytest.fixture(scope="module")
def synthetic_neural_splits(tmp_path_factory):
    """Build synthetic H&M data plus train/val frames, vocab, and sequence tables."""
    tmp = tmp_path_factory.mktemp("hm_neural")
    make_raw(tmp / "raw")
    data_cfg = make_cfg(tmp)
    build_data(data_cfg, "full")

    check_reranker_splits("ranker_train", "val", data_cfg)
    vocab = api.load_vocab("full", data_cfg)
    cmap, _ = api.load_maps("full", data_cfg)
    c_idx = dict(zip(cmap["customer_id"], cmap["customer_idx"]))

    train_cands = generate_fallback_candidates(
        "ranker_train", variant="full", data_cfg=data_cfg, top_k=28
    )
    train_frame = build_ranking_frame(
        train_cands, split="ranker_train", variant="full", data_cfg=data_cfg
    )
    train_labeled = attach_labels(
        train_frame, split="ranker_train", variant="full", data_cfg=data_cfg
    )
    train_ready = prepare_training_frame(
        train_labeled, drop_zero_positive_groups=True, seed=42
    )
    train_seqs = UserSequenceTable.from_split(
        "ranker_train",
        users=train_ready["customer_idx"].unique(),
        seq_len=5,
        variant="full",
        data_cfg=data_cfg,
    )

    val_cands = generate_fallback_candidates(
        "val", variant="full", data_cfg=data_cfg, top_k=20
    )
    val_frame = build_ranking_frame(
        val_cands, split="val", variant="full", data_cfg=data_cfg
    )
    val_labeled = attach_labels(
        val_frame, split="val", variant="full", data_cfg=data_cfg
    )
    val_targets = api.load_targets("val", "full", data_cfg)
    val_seqs = UserSequenceTable.from_split(
        "val",
        users=val_frame["customer_idx"].unique(),
        seq_len=5,
        variant="full",
        data_cfg=data_cfg,
    )

    return vocab, c_idx, train_ready, train_seqs, val_frame, val_labeled, val_seqs, val_targets


def _fast_neural_params(loss: str) -> dict:
    return {
        "loss": loss,
        "seq_len": 5,
        "item_emb_dim": 8,
        "cat_emb_dim": 4,
        "cross_layers": 2,
        "hidden_dims": [32, 16],
        "dropout": 0.1,
        "users_per_batch": 8,
        "batch_size": 64,
        "lr": 1e-2,
        "weight_decay": 1e-4,
        "epochs": 4,
        "patience": 2,
    }


def _make_clean_signal_data(
    n_users: int, items_per_user: int, start_user: int = 1
) -> tuple[pl.DataFrame, UserSequenceTable, dict[str, int]]:
    """Build a small synthetic dataset with a clear ranking & sequence signal."""
    rows: list[dict] = []
    seq_rows: list[dict] = []
    for offset in range(n_users):
        user_id = start_user + offset
        seq_rows.append({"customer_idx": user_id, "seq": [1, 2, 1]})
        for pos in range(items_per_user):
            is_pos = 1 if pos == 0 else 0
            row: dict = {
                "customer_idx": user_id,
                "article_idx": pos + 1,
                LABEL_COL: is_pos,
            }
            for col in CATEGORICAL_COLS:
                row[col] = 1
            for col in NUMERICAL_COLS:
                row[col] = 0.0
            row["retrieval_rank"] = float(pos + 1)
            row["retrieval_score"] = 4.0 if is_pos else 0.1 * float(items_per_user - pos)
            row["user_item_purchase_count"] = 2.0 if is_pos else 0.0
            row["user_bought_item_before"] = 1.0 if is_pos else 0.0
            rows.append(row)

    frame = pl.DataFrame(rows)
    cast_exprs = [
        pl.col("customer_idx").cast(pl.Int32),
        pl.col("article_idx").cast(pl.Int32),
        pl.col(LABEL_COL).cast(pl.Int8),
    ]
    for col in CATEGORICAL_COLS:
        cast_exprs.append(pl.col(col).cast(pl.Int32))
    for col in NUMERICAL_COLS:
        cast_exprs.append(pl.col(col).cast(pl.Float32))
    frame = frame.with_columns(cast_exprs)

    seq_df = pl.DataFrame(seq_rows)
    seq_table = UserSequenceTable.from_dataframe(seq_df, seq_len=5)

    vocab = {"article_idx": items_per_user + 2}
    for col in CATEGORICAL_COLS:
        if col not in ("age_bucket", "fav_index_group_no_code"):
            vocab[col] = 4
    return frame, seq_table, vocab


# ---------- dataset, scaler, and metric helpers ----------

def test_numerical_scaler_fit_transform_and_roundtrip():
    x = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    scaler = NumericalScaler(clip_value=2.0).fit(x)

    out = scaler.transform(x)
    assert out.dtype == np.float32
    # Constant second column stays 0 without NaN.
    assert np.allclose(out[:, 1], 0.0)
    assert np.isfinite(out).all()

    extreme = np.array([[1000.0, 5.0], [-1000.0, 5.0]], dtype=np.float32)
    clipped = scaler.transform(extreme)
    assert clipped[0, 0] == pytest.approx(2.0)
    assert clipped[1, 0] == pytest.approx(-2.0)

    restored = NumericalScaler.from_dict(scaler.to_dict())
    assert np.allclose(restored.transform(x), out)


def test_user_sequence_table_cold_and_warm_lookup(synthetic_neural_splits):
    _, c_idx, _, _, _, _, val_seqs, _ = synthetic_neural_splits
    cold_u = c_idx[cid(COLD_CUST)]

    # Cold user maps to row 0 (all zeros).
    cold_idx = val_seqs.lookup_row_indices(np.array([cold_u, 999999], dtype=np.int32))
    assert cold_idx.tolist() == [0, 0]
    assert np.all(val_seqs.sequences[0] == 0)

    # Every stored warm user maps to a non-zero row with at least one non-zero article.
    if val_seqs.customer_ids.size > 0:
        warm_u = int(val_seqs.customer_ids[0])
        warm_idx = val_seqs.lookup_row_indices(np.array([warm_u], dtype=np.int32))
        assert warm_idx[0] >= 1
        assert val_seqs.sequences[warm_idx[0]].max() > 0


def test_batch_iterators_cover_all_rows_and_preserve_groups():
    rng = np.random.default_rng(0)
    rows = np.concatenate(list(iter_row_batches(17, batch_size=5, shuffle=True, rng=rng)))
    assert sorted(rows.tolist()) == list(range(17))

    groups = np.array([3, 5, 2, 4], dtype=np.int32)
    seen_rows: list[int] = []
    seen_sizes: list[int] = []
    for row_idx, batch_sizes in iter_group_batches(groups, users_per_batch=2, shuffle=True, rng=rng):
        assert len(row_idx) == sum(batch_sizes)
        seen_rows.extend(row_idx.tolist())
        seen_sizes.extend(batch_sizes)
    assert sorted(seen_rows) == list(range(14))
    assert sorted(seen_sizes) == [2, 3, 4, 5]


def test_target_attention_cold_user_zero_output_and_finite_grads():
    torch.manual_seed(0)
    attn = TargetAttention(emb_dim=8, max_seq_len=5)
    target = torch.randn(3, 8, requires_grad=True)
    seq_emb = torch.randn(3, 5, 8, requires_grad=True)
    # Row 0 is a cold user (all False mask); rows 1-2 have partial history.
    seq_mask = torch.tensor(
        [
            [False, False, False, False, False],
            [False, False, False, True, True],
            [True, True, True, True, True],
        ]
    )

    pooled, sim = attn(target, seq_emb, seq_mask)
    assert pooled.shape == (3, 8)
    assert sim.shape == (3, 1)
    assert torch.all(pooled[0] == 0.0)
    assert sim[0, 0].item() == 0.0

    loss = pooled.sum() + sim.sum()
    loss.backward()
    assert torch.isfinite(target.grad).all()
    assert torch.isfinite(seq_emb.grad).all()


def test_mean_ap_at_k_and_listnet_loss_hand_calculated():
    # User 1: 2 relevant items ranked 1st (0.9) and 3rd (0.7) -> AP@12 = (1/1 + 2/3) / 2 = 5/6
    # User 2: 0 relevant items -> AP@12 = 0.0
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.8, 0.1], dtype=np.float32)
    labels = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    groups = np.array([4, 2], dtype=np.int32)
    expected_map = ((1.0 + 2.0 / 3.0) / 2.0 + 0.0) / 2.0
    assert mean_ap_at_k(scores, labels, groups, k=12) == pytest.approx(expected_map, abs=1e-6)

    # ListNet ignores zero-positive group cleanly and stays finite.
    logits_t = torch.tensor(scores, requires_grad=True)
    labels_t = torch.tensor(labels)
    loss = compute_listnet_loss(logits_t, labels_t, groups.tolist())
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits_t.grad).all()


# ---------- config, error handling, end-to-end training & checkpointing ----------

def test_neural_from_config_and_validation_errors(synthetic_neural_splits):
    vocab = synthetic_neural_splits[0]
    cfg = load_config()
    ranker = NeuralReranker.from_config(cfg, vocab=vocab, device="cpu")
    assert ranker.loss_name == "listnet"

    bce_ranker = NeuralReranker.from_config(cfg, vocab=vocab, loss="bce", device="cpu")
    assert bce_ranker.loss_name == "bce"

    with pytest.raises(ValueError, match="unsupported neural loss"):
        NeuralReranker(vocab=vocab, params={"loss": "mse"}, device="cpu")
    with pytest.raises(RuntimeError, match="not fitted"):
        ranker.predict_scores(pl.DataFrame())
    with pytest.raises(RuntimeError, match="not fitted"):
        ranker.save("/tmp/unused")
    with pytest.raises(ValueError, match="train_frame is empty"):
        ranker.fit(pl.DataFrame())


@pytest.mark.parametrize("loss_name", ["listnet", "bce"])
def test_neural_end_to_end_train_predict_export_and_reload(
    synthetic_neural_splits, tmp_path, loss_name
):
    vocab, _, train_ready, train_seqs, val_frame, val_labeled, val_seqs, val_targets = (
        synthetic_neural_splits
    )

    ranker = NeuralReranker(
        vocab=vocab, params=_fast_neural_params(loss_name), seed=42, device="cpu"
    )
    summary = ranker.fit(
        train_ready, train_seqs=train_seqs, val_frame=val_labeled, val_seqs=val_seqs
    )

    assert summary["loss"] == loss_name
    assert summary["best_epoch"] >= 1
    assert summary["epochs_run"] >= 1
    assert summary["n_train_rows"] == train_ready.height
    assert summary["n_val_rows"] == val_labeled.height
    assert "val_map@12" in summary["history"][0]

    # Full vs batched inference produce identical finite float32 scores.
    scores_all = ranker.predict_scores(val_frame, seq_table=val_seqs)
    scores_batched = ranker.predict_scores(val_frame, seq_table=val_seqs, batch_size=13)
    assert scores_all.dtype == np.float32
    assert scores_all.shape == (val_frame.height,)
    assert np.isfinite(scores_all).all()
    assert np.allclose(scores_all, scores_batched, atol=1e-5)

    # Empty frame returns empty float32 array.
    empty_scores = ranker.predict_scores(val_frame.head(0), seq_table=val_seqs)
    assert empty_scores.dtype == np.float32 and empty_scores.size == 0

    # Top-12 predictions cover every val user (including cold users) and match Eval Parquet contract.
    top12 = ranker.predict_top_k(val_frame, seq_table=val_seqs, top_k=12)
    val_users = set(val_targets["customer_idx"].to_list())
    assert set(top12["customer_idx"].to_list()) == val_users
    assert top12["rank"].min() == 1
    assert top12["rank"].max() <= 12

    out_parquet = tmp_path / f"neural_{loss_name}_val.parquet"
    exported = export_predictions(
        ranker.score_frame(val_frame, seq_table=val_seqs), out_parquet, top_k=12
    )
    assert out_parquet.exists()
    assert exported.height == top12.height

    # Checkpoint save & reload produces identical predictions.
    ckpt_dir = tmp_path / f"neural_ckpt_{loss_name}"
    ranker.save(ckpt_dir, metadata={"train_split": "ranker_train", "variant": "full"})
    assert (ckpt_dir / "model.pt").exists()
    assert (ckpt_dir / "metadata.json").exists()

    reloaded = NeuralReranker.load(ckpt_dir, device="cpu")
    assert reloaded.loss_name == loss_name
    assert reloaded.best_epoch == ranker.best_epoch
    reloaded_scores = reloaded.predict_scores(val_frame, seq_table=val_seqs)
    assert np.allclose(scores_all, reloaded_scores, atol=1e-5)


@pytest.mark.parametrize("loss_name", ["listnet", "bce"])
def test_neural_learns_clear_ranking_signal(loss_name):
    train_df, train_seqs, vocab = _make_clean_signal_data(n_users=24, items_per_user=6, start_user=1)
    test_df, test_seqs, _ = _make_clean_signal_data(n_users=10, items_per_user=6, start_user=100)

    params = _fast_neural_params(loss_name)
    params["epochs"] = 12
    params["dropout"] = 0.0
    ranker = NeuralReranker(vocab=vocab, params=params, seed=7, device="cpu")
    summary = ranker.fit(train_df, train_seqs=train_seqs, val_frame=None)

    losses = [row["train_loss"] for row in summary["history"]]
    assert losses[-1] < losses[0]

    # Positive article is always article_idx == 1; model should rank it #1 for every held-out user.
    top1 = ranker.predict_top_k(test_df, seq_table=test_seqs, top_k=1)
    assert top1.height == 10
    assert top1["article_idx"].to_list() == [1] * 10
