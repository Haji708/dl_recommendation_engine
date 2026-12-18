"""Build the files the API serves, from the processed data and (optionally) the trained retriever.

    python -m src.serving.export                     # base artifacts + two-tower if the checkpoint exists
    python -m src.serving.export --steps base        # popular + recent purchases only (no torch needed)
    python -m src.serving.export --steps two_tower --checkpoint checkpoints/best_twotower.pt

Everything is computed "as of" the `serve` cutoff (configs/data.yaml): the API recommends
for the week after the data ends, using only data before that date.

Output (artifacts/serving/, gitignored, about 100 MB + 120 MB with the two-tower):
    manifest.json              what was built, from what, with sizes
    articles.json              article_idx -> article_id, name, type, colour, group
    customer_keys.npy          first 16 hex digits of every customer_id as uint64, sorted
    customer_rows.npy          customer_idx aligned with customer_keys
    popular.npy                article_idx by sales in the last week (PopularityBaseline "1w")
    recent_indptr.npy          CSR over customer_idx: the customer's last distinct purchases,
    recent_items.npy             most recent first (recent_items() of the evaluation module)
    sample_customers.json      a few real customer_ids for the demo page
    tt_item_emb.npy            two-tower item vectors, float32, L2-normalised (row 0 = padding)
    tt_user_rows.npy           customer_idx that have a trained ID embedding, sorted
    tt_user_emb.npy            their user vectors, float16, L2-normalised

The popular and recent lists come from src.evaluation.baselines, so the served baselines are
exactly the ones reported in the evaluation tables. The two-tower vectors come from the
retrieval module's own model class and feature lookups; nothing is re-implemented here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # team_04/
DEFAULT_OUT = ROOT / "artifacts" / "serving"
DEFAULT_CKPT = ROOT / "checkpoints" / "best_twotower.pt"
DEFAULT_KWARGS = ROOT / "configs" / "model_kwargs.json"

N_POPULAR = 200  # enough to fill any list of up to 100 items after removing a user's own items
N_RECENT = 12  # the recent-purchase baseline keeps a user's last 12 distinct articles
SEQ_LEN = 50  # retrieval module's history length
N_PRICE_BINS = 7  # retrieval module's price buckets
N_SAMPLE_CUSTOMERS = 24


def customer_key(customer_id: str) -> int:
    """64-bit key of a hashed H&M customer_id (its first 16 hex digits)."""
    return int(customer_id[:16], 16)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _float(x) -> float | None:
    """A JSON-safe float from a python, numpy or torch scalar."""
    return None if x is None else float(x.item() if hasattr(x, "item") else x)


def _save(out: Path, name: str, array: np.ndarray) -> dict:
    path = out / name
    np.save(path, array)
    return {"file": name, "shape": list(array.shape), "dtype": str(array.dtype), "mb": round(path.stat().st_size / 2**20, 2)}


def build_base(out: Path, split: str, variant: str, cfg: dict | None = None) -> dict:
    """Article metadata, customer lookup, popular list and each customer's recent purchases."""
    from src.data import api
    from src.evaluation.baselines import PopularityBaseline, recent_items

    vocab = api.load_vocab(variant, cfg)
    n_customers, n_items = int(vocab["customer_idx"]), int(vocab["article_idx"])

    # --- articles: lists indexed by article_idx, slot 0 is padding ---
    arts = api.load_articles(variant, cfg).sort("article_idx")
    meta = {name: [""] * n_items for name in ("article_id", "name", "type", "colour", "group")}
    idx = arts["article_idx"].to_list()
    for name, col in [("article_id", "article_id"), ("name", "prod_name"), ("type", "product_type_name"),
                      ("colour", "colour_group_name"), ("group", "index_group_name")]:
        values = arts[col].fill_null("").to_list()
        for i, v in zip(idx, values):
            meta[name][i] = v
    (out / "articles.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # --- customer_id -> customer_idx via a sorted 64-bit key ---
    cmap, _ = api.load_maps(variant, cfg)
    keys = np.array([customer_key(c) for c in cmap["customer_id"].to_list()], dtype=np.uint64)
    rows = cmap["customer_idx"].to_numpy().astype(np.int32)
    order = np.argsort(keys, kind="stable")
    keys, rows = keys[order], rows[order]
    if np.any(keys[1:] == keys[:-1]):
        raise RuntimeError("two customer_ids share their first 16 hex digits; widen customer_key()")

    # --- popular: the evaluation baseline, fitted on the serve cutoff ---
    # (what PopularityBaseline.fit_split does for mode "1w", with our cfg passed through)
    pop = PopularityBaseline(mode="1w").fit(items=api.load_item_features(split, variant, cfg))
    popular = np.asarray(pop.top(N_POPULAR), dtype=np.int32)

    # --- recent purchases: recent_items() for every customer with a history ---
    seqs = api.load_user_sequences(split, variant, cfg)
    indptr = np.zeros(n_customers + 1, dtype=np.int64)
    lists: dict[int, list[int]] = {}
    for cust, seq in zip(seqs["customer_idx"].to_list(), seqs["seq"].to_list()):
        picks = recent_items(seq, N_RECENT)
        if picks:
            lists[cust] = picks
            indptr[cust + 1] = len(picks)
    np.cumsum(indptr, out=indptr)
    items = np.zeros(int(indptr[-1]), dtype=np.int32)
    for cust, picks in lists.items():
        items[indptr[cust]:indptr[cust + 1]] = picks

    files = {
        "customer_keys": _save(out, "customer_keys.npy", keys),
        "customer_rows": _save(out, "customer_rows.npy", rows),
        "popular": _save(out, "popular.npy", popular),
        "recent_indptr": _save(out, "recent_indptr.npy", indptr),
        "recent_items": _save(out, "recent_items.npy", items),
    }
    files["articles"] = {"file": "articles.json", "mb": round((out / "articles.json").stat().st_size / 2**20, 2)}
    return {
        "n_customers": n_customers,
        "n_items": n_items,
        "n_customers_with_history": len(lists),
        "popular_mode": "1w",
        "files": files,
    }


def write_samples(out: Path, variant: str, candidates: np.ndarray, seed: int = 42, cfg: dict | None = None) -> None:
    """A few real customer_ids with a purchase history, for the demo page and the latency test."""
    from src.data import api

    cmap, _ = api.load_maps(variant, cfg)
    rng = np.random.default_rng(seed)
    picked = rng.choice(candidates, size=min(N_SAMPLE_CUSTOMERS, len(candidates)), replace=False)
    ids = dict(zip(cmap["customer_idx"].to_list(), cmap["customer_id"].to_list()))
    (out / "sample_customers.json").write_text(json.dumps([ids[int(c)] for c in sorted(picked)], indent=1))


def build_two_tower(out: Path, split: str, variant: str, checkpoint: Path, kwargs_path: Path,
                    train_split: str, batch_size: int = 8192) -> dict:
    """Item and user vectors of the trained TwoTower, for the customers it was trained on."""
    import os

    import torch

    os.environ.setdefault("RECSYS_DATA", variant)
    if str(ROOT.parent) not in sys.path:  # the retrieval module imports team_04.src...
        sys.path.insert(0, str(ROOT.parent))
    from team_04.src.retrieval.batch_builder import prepare_retrieval_artifacts
    from team_04.src.retrieval.retriever import TwoTower

    from src.data import api

    t0 = time.time()
    # mmap: the file also holds the optimizer state (about 2/3 of its 1.1 GB), which we never read
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    # The training notebook stores the constructor arguments in the checkpoint; older ones did not.
    model_kwargs = ckpt.get("model_kwargs") or json.loads(kwargs_path.read_text())
    model = TwoTower(**model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    art = prepare_retrieval_artifacts(split=split, seq_len=SEQ_LEN, n_price_bins=N_PRICE_BINS, device="cpu")
    seq, age, club = art["seq_lookup"], art["age_lookup"], art["club_lookup"]
    feat, price = art["feat_lookup"], art["price_bucket_lookup"]
    n_items = int(model_kwargs["n_items"])
    if feat.shape[0] != n_items:
        raise RuntimeError(f"feature lookup has {feat.shape[0]} items, the checkpoint {n_items}")

    def dummy_user(n):
        return {"customer_id": torch.zeros(n, dtype=torch.long),
                "hist_item_ids": torch.zeros((n, SEQ_LEN), dtype=torch.long),
                "age_bucket_id": torch.zeros(n, dtype=torch.long),
                "club_id": torch.zeros(n, dtype=torch.long)}

    def dummy_item(n):
        return {"item_id": torch.zeros(n, dtype=torch.long),
                "feat_ids": torch.zeros((n, feat.shape[1]), dtype=torch.long),
                "price_bucket_id": torch.zeros(n, dtype=torch.long)}

    with torch.no_grad():
        item_vecs = []
        for s in range(0, n_items, batch_size):
            a = np.arange(s, min(s + batch_size, n_items))
            i = {"item_id": torch.from_numpy(a),
                 "feat_ids": torch.from_numpy(feat[a]),
                 "price_bucket_id": torch.from_numpy(price[a])}
            _, iv = model(dummy_user(len(a)), i)
            item_vecs.append(iv.float().numpy())
        item_emb = np.concatenate(item_vecs).astype(np.float32)
        item_emb[0] = 0.0  # padding article: never retrieved

        # Only customers seen in the retriever's training window have a trained ID embedding;
        # everyone else falls back to recent purchases / popular items in the API.
        trained = api.load_history(train_split, variant, lazy=True).select("customer_idx").unique().collect()
        users = np.sort(trained["customer_idx"].to_numpy().astype(np.int64))
        user_vecs = []
        for s in range(0, len(users), batch_size):
            u = users[s:s + batch_size]
            c = {"customer_id": torch.from_numpy(u),
                 "hist_item_ids": torch.from_numpy(seq[u]),
                 "age_bucket_id": torch.from_numpy(age[u]),
                 "club_id": torch.from_numpy(club[u])}
            uv, _ = model(c, dummy_item(len(u)))
            user_vecs.append(uv.float().numpy())
        user_emb = np.concatenate(user_vecs).astype(np.float16)

    files = {
        "tt_item_emb": _save(out, "tt_item_emb.npy", item_emb),
        "tt_user_rows": _save(out, "tt_user_rows.npy", users.astype(np.int32)),
        "tt_user_emb": _save(out, "tt_user_emb.npy", user_emb),
    }
    return {
        "checkpoint": str(checkpoint.relative_to(ROOT) if checkpoint.is_relative_to(ROOT) else checkpoint),
        "checkpoint_mb": round(checkpoint.stat().st_size / 2**20, 1),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_train_loss": _float(ckpt.get("train_loss", ckpt.get("loss"))),
        # validation metrics the notebook recorded for this checkpoint (val split, 2020-09-09 cutoff)
        "checkpoint_val_metrics": {k: _float(v) for k, v in (ckpt.get("val_metrics") or {}).items()},
        "train_split": train_split,
        "n_parameters": int(n_params),
        "weights_fp32_mb": round(n_params * 4 / 2**20, 1),
        "dim": int(item_emb.shape[1]),
        "n_users": int(len(users)),
        "export_seconds": round(time.time() - t0, 1),
        "files": files,
    }


def run(out: Path, split: str = "serve", variant: str = "full", steps=("base",), checkpoint: Path = DEFAULT_CKPT,
        kwargs_path: Path = DEFAULT_KWARGS, train_split: str = "ranker_train", cfg: dict | None = None) -> dict:
    """Run the export steps into `out` and write manifest.json. Returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({"split": split, "variant": variant})

    for step in steps:
        t0 = time.time()
        if step == "base":
            manifest["base"] = build_base(out, split, variant, cfg)
        elif step == "two_tower":
            manifest["two_tower"] = build_two_tower(out, split, variant, checkpoint, kwargs_path, train_split)
        else:
            raise SystemExit(f"unknown step {step!r}; choose from base, two_tower")
        manifest[step]["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest[step]["git_commit"] = _git_commit()
        print(f"[export] {step} done in {time.time() - t0:.1f}s")

    # Demo customers: prefer ones every model can serve (8+ past purchases, a two-tower vector).
    counts = np.diff(np.load(out / "recent_indptr.npy"))
    rich = np.flatnonzero(counts >= 8)
    if (out / "tt_user_rows.npy").exists():
        rich = np.intersect1d(rich, np.load(out / "tt_user_rows.npy"))
    write_samples(out, variant, rich if len(rich) else np.flatnonzero(counts > 0), cfg=cfg)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["full", "dev"], default="full")
    ap.add_argument("--split", default="serve", help="feature cutoff to serve from (default: serve)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--steps", default="auto",
                    help="comma list of base,two_tower; 'auto' = base, plus two_tower if the checkpoint exists")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--model-kwargs", type=Path, default=DEFAULT_KWARGS)
    ap.add_argument("--train-split", default="ranker_train", help="split the checkpoint was trained on")
    args = ap.parse_args()

    steps = ["base", "two_tower"] if args.steps == "auto" else [s.strip() for s in args.steps.split(",")]
    if args.steps == "auto" and not args.checkpoint.exists():
        print(f"[export] no checkpoint at {args.checkpoint}: skipping the two-tower step")
        steps = ["base"]
    manifest = run(args.out, args.split, args.variant, steps, args.checkpoint, args.model_kwargs, args.train_split)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
