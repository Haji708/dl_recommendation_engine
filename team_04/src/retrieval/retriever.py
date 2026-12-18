import torch, torch.nn as nn, torch.nn.functional as F
from team_04.src.data import api
import numpy as np
import polars as pl
class TwoTowerID(nn.Module):
    def __init__(self, n_customers, n_items, dim=64):
        super().__init__()
        self.customer_emb = nn.Embedding(n_customers, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.customer_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, u, i):
        return F.normalize(self.customer_emb(u), dim=-1), F.normalize(self.item_emb(i), dim=-1)


class TwoTower(nn.Module):
    def __init__(
        self,
        n_customers,
        n_items,
        item_feat_cardinalities,
        price_bucket_cardinality,
        n_age_buckets,
        n_club_buckets,
        hist_emb_dim=16,
        age_emb_dim=4,
        club_emb_dim=4,
        item_feat_emb_dim=16,
        id_emb_dim=64,
        out_dim=64,
        recency_decay=0.1,
        last_item_alpha=0.25,
        cust_emb_dropout=0.2,
    ):
        super().__init__()
        self.n_customers = int(n_customers)
        self.n_items = int(n_items)
        self.recency_decay = float(recency_decay)
        self.last_item_alpha = float(last_item_alpha)

        self.customer_id_emb = nn.Embedding(self.n_customers, id_emb_dim)
        self.customer_hist_emb = nn.Embedding(self.n_items, hist_emb_dim, padding_idx=0)
        self.age_emb = nn.Embedding(n_age_buckets, age_emb_dim)
        self.club_emb = nn.Embedding(n_club_buckets, club_emb_dim)
        self.cust_drop = nn.Dropout(cust_emb_dropout)

        item_cards = torch.as_tensor(item_feat_cardinalities, dtype=torch.long)
        self.item_feat_cardinalities = item_feat_cardinalities
        item_offsets = torch.cat([
            torch.zeros(1, dtype=torch.long),
            torch.cumsum(item_cards[:-1], dim=0),
        ])
        self.register_buffer("item_offsets", item_offsets)
        self.item_id_emb = nn.Embedding(self.n_items, id_emb_dim)
        self.item_feat_emb = nn.Embedding(int(item_cards.sum().item()), item_feat_emb_dim)
        self.item_price_emb = nn.Embedding(price_bucket_cardinality, item_feat_emb_dim)

        user_in_dim = id_emb_dim + hist_emb_dim + age_emb_dim + club_emb_dim
        item_in_dim = id_emb_dim + (len(item_cards) + 1) * item_feat_emb_dim  # +1 for price_emb

        self.user_mlp = nn.Sequential(
            nn.Linear(user_in_dim, 256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(item_in_dim, 256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, c: dict[str, torch.Tensor], i: dict[str, torch.Tensor]):
        # --- User tower ---
        hist_ids = c["hist_item_ids"]              # (B, N), 0 = <PAD>
        h_vecs = self.customer_hist_emb(hist_ids)  # (B, N, hist_emb_dim)
        B, N, D = h_vecs.shape
        device = h_vecs.device

        # positions: 0 (oldest slot) .. N-1 (newest slot); age: N-1 .. 0
        positions = torch.arange(N, device=device, dtype=h_vecs.dtype)
        age = (N - 1) - positions
        recency_w = torch.exp(-self.recency_decay * age).view(1, N, 1)

        valid_mask = (hist_ids != 0).unsqueeze(-1).to(h_vecs.dtype)
        weights = valid_mask * recency_w
        denom = weights.sum(dim=1).clamp(min=1e-6)
        pooled_hist = (h_vecs * weights).sum(dim=1) / denom  # (B, hist_emb_dim)

        # Last non-pad item embedding residual (newest item is on the right after left-padding)
        has_any = (hist_ids != 0).any(dim=1)
        last_idx = (N - 1) - torch.argmax((hist_ids != 0).to(torch.int64).flip(dims=[1]), dim=1)
        batch_arange = torch.arange(B, device=device)
        last_vec = torch.where(
            has_any.unsqueeze(-1),
            h_vecs[batch_arange, last_idx],
            torch.zeros_like(pooled_hist),
        )
        alpha = self.last_item_alpha
        hist_repr = (1.0 - alpha) * pooled_hist + alpha * last_vec

        # Safe customer_id lookup + dropout so cold users rely on age/club/history
        cust_ids = torch.where(
            (c["customer_id"] >= 0) & (c["customer_id"] < self.n_customers),
            c["customer_id"],
            torch.zeros_like(c["customer_id"]),
        )
        cust_vec = self.cust_drop(self.customer_id_emb(cust_ids))
        age_vec = self.age_emb(c["age_bucket_id"])
        club_vec = self.club_emb(c["club_id"])

        user_emb = self.user_mlp(torch.cat([cust_vec, hist_repr, age_vec, club_vec], dim=-1))

        # --- Item tower ---
        item_ids = torch.where(
            (i["item_id"] >= 0) & (i["item_id"] < self.n_items),
            i["item_id"],
            torch.zeros_like(i["item_id"]),
        )
        item_id_vec = self.item_id_emb(item_ids)
        feat_ids = i["feat_ids"] + self.item_offsets.unsqueeze(0)
        item_feat_vec = self.item_feat_emb(feat_ids).flatten(start_dim=1)
        item_price_vec = self.item_price_emb(i["price_bucket_id"])
        item_emb = self.item_mlp(torch.cat([item_id_vec, item_feat_vec, item_price_vec], dim=-1))

        return F.normalize(user_emb, dim=-1), F.normalize(item_emb, dim=-1)

    def in_batch_loss(
        self,
        cv,
        iv,
        customers,
        items,
        temp=0.1,
        log_q=1,
        use_correction=False,
        log_q_scale=1.0,
    ):
        logits = (cv @ iv.T) / temp
        if use_correction:
            q_vec = log_q.to(device=items.device, dtype=logits.dtype)
            logits = logits - float(log_q_scale) * q_vec[items][None, :]

        eye = torch.eye(len(items), dtype=torch.bool, device=items.device)
        same_item = items[:, None] == items[None, :]
        same_customer = customers[:, None] == customers[None, :]
        false_neg = (same_item | same_customer) & ~eye

        logits = logits.masked_fill(false_neg, -1e9)
        labels = torch.arange(len(items), device=items.device)
        acc = (logits.argmax(1) == labels).float().mean()
        return F.cross_entropy(logits, labels), acc



