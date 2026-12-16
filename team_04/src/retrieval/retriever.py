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
    ):
        super().__init__()
        self.customer_id_emb = nn.Embedding(n_customers, id_emb_dim)
        self.customer_hist_emb = nn.Embedding(n_items, hist_emb_dim, padding_idx=0)
        self.age_emb = nn.Embedding(n_age_buckets, age_emb_dim)
        self.club_emb = nn.Embedding(n_club_buckets, club_emb_dim)

        item_cards = torch.as_tensor(item_feat_cardinalities, dtype=torch.long)
        self.item_feat_cardinalities = item_feat_cardinalities
        item_offsets = torch.cat([
            torch.zeros(1, dtype=torch.long),
            torch.cumsum(item_cards[:-1], dim=0),
        ])
        self.register_buffer("item_offsets", item_offsets)
        self.item_id_emb = nn.Embedding(n_items, id_emb_dim)
        self.item_feat_emb = nn.Embedding(int(item_cards.sum().item()), item_feat_emb_dim)
        self.item_price_emb = nn.Embedding(price_bucket_cardinality, item_feat_emb_dim)
        user_in_dim = id_emb_dim + hist_emb_dim + age_emb_dim + club_emb_dim
        item_in_dim = id_emb_dim + (len(item_cards)+1) * item_feat_emb_dim #len(item_cards)+1 for the price_emb

        self.user_mlp = nn.Sequential(
            nn.Linear(user_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(item_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )
        
        
    def forward(self, c: dict[str, torch.Tensor], i: dict[str, torch.Tensor]): #c = dict(customer_id,age_bucket_id, club_id,hist_item_ids) ; i = dict(item_id, List[] feat_ids,price_bucket)
        # --- User tower ---
        hist_ids = c["hist_item_ids"]              # (B, N), 0 = <PAD>
        h_vecs = self.customer_hist_emb(hist_ids)  # (B, N, hist_dim)
        mask = (hist_ids != 0).unsqueeze(-1).float()
        pooled_hist = (h_vecs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, hist_dim)

        age_vec = self.age_emb(c["age_bucket_id"])  # (B, age_dim)
        club_vec = self.club_emb(c["club_id"])      # (B, club_dim)
        cust_vec = self.customer_id_emb(c["customer_id"])

        user_emb = self.user_mlp(torch.cat([cust_vec,pooled_hist, age_vec, club_vec], dim=-1))  # (B, out_dim)

        # --- Item tower ---
        item_id_vec = self.item_id_emb(i["item_id"])                # (B, id_emb_dim)
        feat_ids = i["feat_ids"] + self.item_offsets.unsqueeze(0)   # (B, n_item_feats)
        item_feat_vec = self.item_feat_emb(feat_ids).flatten(start_dim=1)  # (B, n_item_feats * item_feat_emb_dim)
        item_price_vec  = self.item_price_emb(i["price_bucket_id"])
        item_emb = self.item_mlp(torch.cat([item_id_vec, item_feat_vec,item_price_vec], dim=-1))  # (B, out_dim)
        
        return F.normalize(user_emb,dim=-1) , F.normalize(item_emb,dim=-1)

    

    def in_batch_loss(self,cv, iv, customers, items, temp=0.1,log_q=1, use_correction=False):
        logits = (cv @ iv.T) / temp
        if use_correction:
            logits = logits - log_q.to(items.device)[items][None, :]

        eye = torch.eye(len(items), dtype=torch.bool, device=items.device)
        same_item = items[:, None] == items[None, :]
        same_customer = customers[:, None] == customers[None, :]
        false_neg = (same_item | same_customer) & ~eye     

        logits = logits.masked_fill(false_neg, -1e9)
        labels = torch.arange(len(items), device=items.device)
        acc = (logits.argmax(1) == labels).float().mean()
        return F.cross_entropy(logits, labels), acc




