from __future__ import annotations
import sys
from collections.abc import Sequence
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from pathlib import Path
current = Path.cwd().resolve()
team_dir = next((p for p in [current, *current.parents] if p.name == "team_04"), None)
assert team_dir is not None, "Could not locate team_04 directory"
if team_dir and str(team_dir.parent) not in sys.path:
    sys.path.insert(0, str(team_dir.parent))
from team_04.src.evaluation.baselines import PopularityBaseline
from team_04.src.evaluation.evaluate import to_predictions
from team_04.src.evaluation.metrics import PAD, map_at_k, ndcg_at_k, recall_at_k
from team_04.src.evaluation.slices import item_slices, user_slices


@torch.no_grad()
def encode_all_items(
    model,
    art: dict,
    batch_size: int = 4096,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode the full item catalog into L2-normalized embeddings of shape (n_items, d)."""
    model.eval()
    n_items = int(art["model_kwargs"]["n_items"])
    feat_lookup = np.asarray(art["feat_lookup"], dtype=np.int64)
    prices = np.asarray(art["price_bucket_lookup"], dtype=np.int64)
    seq_len = int(art["seq_lookup"].shape[1])

    dummy_c = {
        "customer_id": torch.zeros((1,), dtype=torch.long, device=device),
        "hist_item_ids": torch.zeros((1, seq_len), dtype=torch.long, device=device),
        "age_bucket_id": torch.zeros((1,), dtype=torch.long, device=device),
        "club_id": torch.zeros((1,), dtype=torch.long, device=device),
    }

    item_vecs = []
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        a_idx = np.arange(start, end, dtype=np.int64)
        a_feat = np.clip(a_idx, 0, max(feat_lookup.shape[0] - 1, 0))
        a_price = np.clip(a_idx, 0, max(prices.shape[0] - 1, 0))

        i_batch = {
            "item_id": torch.from_numpy(a_idx).to(device=device, dtype=torch.long),
            "feat_ids": torch.from_numpy(feat_lookup[a_feat]).to(device=device, dtype=torch.long),
            "price_bucket_id": torch.from_numpy(prices[a_price]).to(device=device, dtype=torch.long),
        }
        c_rep = {k: v.expand(end - start, *v.shape[1:]) for k, v in dummy_c.items()}
        _, iv = model(c_rep, i_batch)
        item_vecs.append(F.normalize(iv.float(), dim=-1))

    return torch.cat(item_vecs, dim=0)


def build_pop_prior(pop_baseline: PopularityBaseline, n_items: int) -> np.ndarray:
    """Build a normalized rank-discounted popularity prior vector of shape (n_items,)."""
    prior = np.zeros(n_items, dtype=np.float32)
    if not pop_baseline.ranked:
        return prior
    for rank_0, art_idx in enumerate(pop_baseline.ranked):
        idx = int(art_idx)
        if idx != PAD and 0 <= idx < n_items:
            prior[idx] = 1.0 / np.log2(rank_0 + 2.0)
    norm = float(np.linalg.norm(prior))
    if norm > 0.0:
        prior /= norm
    return prior


@torch.no_grad()
def twotower_to_pred_frame(
    model,
    art: dict,
    users: Sequence[int] | np.ndarray,
    top_k: int = 100,
    user_batch_size: int = 2048,
    item_batch_size: int = 4096,
    pop_prior: np.ndarray | None = None,
    cold_blend_weight: float = 0.0,
    device: str = "cpu",
) -> pl.DataFrame:
    """Score `users` against all items and return a Polars frame matching PRED_COLUMNS."""
    model.eval()
    users_arr = np.asarray(users, dtype=np.int64)
    item_matrix = encode_all_items(model, art, batch_size=item_batch_size, device=device)
    n_items = item_matrix.shape[0]
    k_eff = min(int(top_k), n_items)

    seq_lookup = np.asarray(art["seq_lookup"], dtype=np.int64)
    age_lookup = np.asarray(art["age_lookup"], dtype=np.int64)
    club_lookup = np.asarray(art["club_lookup"], dtype=np.int64)
    feat_lookup = np.asarray(art["feat_lookup"], dtype=np.int64)
    n_cust_rows = seq_lookup.shape[0]

    dummy_i = {
        "item_id": torch.zeros((1,), dtype=torch.long, device=device),
        "feat_ids": torch.zeros((1, feat_lookup.shape[1]), dtype=torch.long, device=device),
        "price_bucket_id": torch.zeros((1,), dtype=torch.long, device=device),
    }

    prior_t = (
        torch.from_numpy(np.asarray(pop_prior, dtype=np.float32)).to(device=device).unsqueeze(0)
        if (pop_prior is not None and cold_blend_weight > 0.0)
        else None
    )

    cust_chunks, art_chunks, rank_chunks, score_chunks = [], [], [], []
    ranks_1based = np.arange(1, k_eff + 1, dtype=np.int64)

    for start in range(0, len(users_arr), user_batch_size):
        u_batch = users_arr[start : start + user_batch_size]
        u_safe = np.clip(u_batch, 0, max(n_cust_rows - 1, 0))
        seq_batch = seq_lookup[u_safe]

        c_batch = {
            "customer_id": torch.from_numpy(u_safe).to(device=device, dtype=torch.long),
            "hist_item_ids": torch.from_numpy(seq_batch).to(device=device, dtype=torch.long),
            "age_bucket_id": torch.from_numpy(
                age_lookup[np.clip(u_safe, 0, max(len(age_lookup) - 1, 0))]
            ).to(device=device, dtype=torch.long),
            "club_id": torch.from_numpy(
                club_lookup[np.clip(u_safe, 0, max(len(club_lookup) - 1, 0))]
            ).to(device=device, dtype=torch.long),
        }
        i_rep = {k: v.expand(len(u_safe), *v.shape[1:]) for k, v in dummy_i.items()}
        uv, _ = model(c_batch, i_rep)
        uv = F.normalize(uv.float(), dim=-1)

        scores = uv @ item_matrix.T
        if prior_t is not None:
            has_hist = (seq_batch != PAD).any(axis=1)
            cold_mask = torch.from_numpy(~has_hist).to(device=scores.device, dtype=scores.dtype).unsqueeze(1)
            scores = scores + float(cold_blend_weight) * cold_mask * prior_t

        top_vals, top_idx = torch.topk(scores, k=k_eff, dim=-1)

        b_len = len(u_batch)
        cust_chunks.append(np.repeat(u_batch, k_eff))
        art_chunks.append(top_idx.cpu().numpy().reshape(-1).astype(np.int64))
        rank_chunks.append(np.tile(ranks_1based, b_len))
        score_chunks.append(top_vals.cpu().numpy().reshape(-1).astype(np.float32))

    return (
        pl.DataFrame({
            "customer_idx": np.concatenate(cust_chunks),
            "article_idx": np.concatenate(art_chunks),
            "rank": np.concatenate(rank_chunks),
            "score": np.concatenate(score_chunks),
        })
        .with_columns(pl.col("score").fill_nan(None))
        .sort(["customer_idx", "rank"])
    )


def targets_to_truth_dict(targets_df: pl.DataFrame) -> tuple[list[int], dict[int, list[int]]]:
    """Extract ordered user list and {customer_idx: [article_idx, ...]} from a targets DataFrame."""
    clean = targets_df.drop_nulls(["customer_idx", "articles"])
    users = clean["customer_idx"].cast(pl.Int64).to_list()
    truth = {
        int(u): [int(a) for a in arts if a is not None and int(a) != PAD]
        for u, arts in zip(users, clean["articles"].to_list())
    }
    return users, truth


def evaluate_predictions_with_package(
    pred_frame: pl.DataFrame,
    targets_df: pl.DataFrame,
    pairs_df: pl.DataFrame | None = None,
    ks: Sequence[int] = (10, 20, 100),
    top_k_ranking: int = 12,
) -> dict:
    """Compute overall metrics and slice breakdowns using the evaluation package."""
    users, truth = targets_to_truth_dict(targets_df)
    preds = to_predictions(pred_frame, users)

    sorted_ks = sorted(set(int(k) for k in ks))
    overall = {
        f"map@{top_k_ranking}": map_at_k(preds, truth, top_k_ranking),
        f"ndcg@{top_k_ranking}": ndcg_at_k(preds, truth, top_k_ranking),
    }
    for k in sorted(set(sorted_ks) | {top_k_ranking}):
        overall[f"recall@{k}"] = recall_at_k(preds, truth, k)

    extra_ks = tuple(k for k in sorted_ks if k != top_k_ranking)
    out = {
        "n_eval_users": float(sum(1 for items in truth.values() if items)),
        "overall": overall,
        "user_slices": user_slices(preds, targets_df, k=top_k_ranking, extra_recall_ks=extra_ks),
    }
    if pairs_df is not None:
        out["item_slices"] = item_slices(preds, pairs_df, ks=sorted(set(sorted_ks) | {top_k_ranking}))
    return out


def evaluate_twotower(
    model,
    art: dict,
    targets_df: pl.DataFrame,
    pairs_df: pl.DataFrame | None = None,
    ks: Sequence[int] = (10, 20, 100),
    top_k_ranking: int = 12,
    user_batch_size: int = 2048,
    item_batch_size: int = 4096,
    pop_prior: np.ndarray | None = None,
    cold_blend_weight: float = 0.0,
    device: str = "cpu",
    return_flat_metrics: bool = False,
) -> dict[str, float] | dict:
    """End-to-end Two-Tower evaluation helper for training loops and slice diagnostics."""
    users, _ = targets_to_truth_dict(targets_df)
    max_k = max(max(ks), top_k_ranking)
    pred_frame = twotower_to_pred_frame(
        model=model,
        art=art,
        users=users,
        top_k=max_k,
        user_batch_size=user_batch_size,
        item_batch_size=item_batch_size,
        pop_prior=pop_prior,
        cold_blend_weight=cold_blend_weight,
        device=device,
    )
    report = evaluate_predictions_with_package(
        pred_frame=pred_frame,
        targets_df=targets_df,
        pairs_df=pairs_df,
        ks=ks,
        top_k_ranking=top_k_ranking,
    )
    if return_flat_metrics:
        flat = {
            f"map@{top_k_ranking}": report["overall"][f"map@{top_k_ranking}"],
            f"ndcg@{top_k_ranking}": report["overall"][f"ndcg@{top_k_ranking}"],
            "mrr": report["overall"][f"map@{top_k_ranking}"],
            "n_eval_users": report["n_eval_users"],
        }
        for k in sorted(set(int(x) for x in ks)):
            flat[f"recall@{k}"] = report["overall"][f"recall@{k}"]
        return flat
    return report


def check_history_overlap(art: dict, targets_df: pl.DataFrame) -> dict[str, float]:
    """Check how often ground-truth target items appear in a user's sequence window."""
    seq_lookup = np.asarray(art["seq_lookup"], dtype=np.int64)
    n_cust_rows, seq_len = seq_lookup.shape

    clean = targets_df.drop_nulls(["customer_idx", "articles"])
    cust_idx = clean["customer_idx"].cast(pl.Int64).to_numpy()
    gt_lists = clean["articles"].to_list()

    total_targets = 0
    in_hist_any = 0
    matches_last_item = 0
    matches_last_5 = 0
    users_with_any_hist_hit = 0

    for u, raw_gt in zip(cust_idx, gt_lists):
        if u < 0 or u >= n_cust_rows or raw_gt is None:
            continue
        gt_set = {int(x) for x in raw_gt if x is not None and int(x) != PAD and int(x) > 0}
        if not gt_set:
            continue

        hist_row = seq_lookup[u]
        hist_nonpad = {int(x) for x in hist_row if int(x) != PAD and int(x) > 0}
        last_1 = {int(seq_lookup[u, -1])} if int(seq_lookup[u, -1]) > 0 else set()
        last_5 = {int(x) for x in seq_lookup[u, -min(5, seq_len) :] if int(x) > 0}

        total_targets += len(gt_set)
        user_hit = False
        for item in gt_set:
            if item in hist_nonpad:
                in_hist_any += 1
                user_hit = True
            if item in last_1:
                matches_last_item += 1
            if item in last_5:
                matches_last_5 += 1
        if user_hit:
            users_with_any_hist_hit += 1

    n_users = max(len(clean), 1)
    denom_items = max(total_targets, 1)
    return {
        "frac_targets_in_seq_lookup": in_hist_any / denom_items,
        "frac_targets_equal_last_seq_item": matches_last_item / denom_items,
        "frac_targets_in_last_5_seq_items": matches_last_5 / denom_items,
        "frac_users_with_hist_overlap": users_with_any_hist_hit / n_users,
    }