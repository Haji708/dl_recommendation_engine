import pandas as pd, numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from retriever import TwoTowerID,in_batch_loss
import time
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print(device)



tx = pd.read_csv("/home/haji708/Desktop/dl_recommendation_engine/team_04/data/raw/transactions_train.csv",
                 usecols=["t_dat", "customer_id", "article_id"],
                 dtype={"article_id": "int64"}, parse_dates=["t_dat"])

# sample customers (fix the seed)
rng = np.random.default_rng(42)
keep = rng.choice(tx.customer_id.unique(), size=int(0.05 * tx.customer_id.nunique()), replace=False)
tx = tx[tx.customer_id.isin(keep)]
last = tx.t_dat.max()
test_start = last - pd.Timedelta(days=6)
val_start  = test_start - pd.Timedelta(days=7)

train = tx[tx.t_dat < val_start]
val   = tx[(tx.t_dat >= val_start) & (tx.t_dat < test_start)]
cust2idx = {c: i + 1 for i, c in enumerate(train.customer_id.unique())}
item2idx = {a: i + 1 for i, a in enumerate(train.article_id.unique())}
train = train.assign(u=train.customer_id.map(cust2idx), i=train.article_id.map(item2idx))

n_users, n_items = len(cust2idx) + 1, len(item2idx) + 1

counts = np.bincount(train.i.values, minlength=n_items) + 1   # +1 avoids log(0)
log_q = torch.log(torch.tensor(counts / counts.sum(), dtype=torch.float32))
model = TwoTowerID(n_users, n_items, dim=64).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
u_np = train.customer_id.map(cust2idx).to_numpy()
i_np = train.article_id.map(item2idx).to_numpy()
v = val.assign(u=val.customer_id.map(cust2idx),
               i=val.article_id.map(item2idx))

# coverage numbers, report these
n_rows = len(v)
print("val customers not in train:", v.u.isna().groupby(v.customer_id).first().sum())
print("val purchases of unseen articles:", v.i.isna().sum(), "of", n_rows)

# the model can only score customers that exist in train
v_known = v[v.u.notna()].copy()
v_known["u"] = v_known.u.astype(int)

# build truth: one set of article indices per customer
# unseen articles are dropped from the sets, but see the note below
truth = (v_known[v_known.i.notna()]
         .assign(i=lambda d: d.i.astype(int))
         .groupby("u")["i"].apply(set).to_dict())
u_t = torch.from_numpy(u_np).long()
i_t = torch.from_numpy(i_np).long()

B=1024

best = 0.0
start= time.time()
for epoch in range(100):
    model.train()                       # recall_at_k switches to eval mode
    perm = torch.randperm(len(u_t))
    total, n = 0.0, 0
    for s in range(0, len(perm) - B + 1, B):
        idx = perm[s:s + B]
        u = u_t[idx].to(device)
        i = i_t[idx].to(device)

        uv, iv = model(u, i)
        loss, acc = in_batch_loss(uv, iv, u, i, log_q, temp=0.1)
        
        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item(); n += 1
    if epoch%10==0:
            print('Loss:',total)
    # evaluate on validation here, log metrics, save a checkpoint
end = time.time()
print("Trained for seconds ",(end-start))
@torch.no_grad()
def recall_at_k(model, truth, k=100, chunk=1024, exclude_seen=None):
    """truth: dict {user_idx: set(item_idx)} for the validation week."""
    model.eval()
    V = F.normalize(model.item_emb.weight, dim=-1)
    users = list(truth.keys())
    recalls = []
    for s in range(0, len(users), chunk):
        ub = torch.tensor(users[s:s + chunk], device=V.device)
        U = F.normalize(model.user_emb(ub), dim=-1)
        scores = U @ V.T
        scores[:, 0] = -1e9                      # padding index
        top = scores.topk(k, dim=1).indices.cpu().numpy()
        for row, uidx in zip(top, users[s:s + chunk]):
            t = truth[uidx]
            recalls.append(len(t.intersection(row)) / len(t))
    return float(np.mean(recalls))
r = recall_at_k(model, truth, k=100)
print(f"epoch {epoch}  loss {total / n:.3f}  last acc {acc.item():.3f}  val recall@100 {r:.4f}")