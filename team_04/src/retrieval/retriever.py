import torch, torch.nn as nn, torch.nn.functional as F


class TwoTowerID(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, u, i):
        return F.normalize(self.user_emb(u), dim=-1), F.normalize(self.item_emb(i), dim=-1)

def in_batch_loss(uv, iv, users, items, log_q, temp=0.1, use_correction=True):
    logits = (uv @ iv.T) / temp
    if use_correction:
        logits = logits - log_q.to(items.device)[items][None, :]

    eye = torch.eye(len(items), dtype=torch.bool, device=items.device)
    same_item = items[:, None] == items[None, :]
    same_user = users[:, None] == users[None, :]
    false_neg = (same_item | same_user) & ~eye     

    logits = logits.masked_fill(false_neg, -1e9)
    labels = torch.arange(len(items), device=items.device)
    acc = (logits.argmax(1) == labels).float().mean()
    return F.cross_entropy(logits, labels), acc
