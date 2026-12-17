"""Load the serving artifacts (src/serving/export.py) and answer one request at a time.

Models, each falling back to the next when it cannot serve a customer:

    two_tower  user vector . item vectors, top-k from a FAISS index   (customer seen in training)
    recent     the customer's last distinct purchases, filled with popular items  (any history)
    popular    best sellers of the last week                                     (everyone)

Only numpy and faiss are needed here: the user and item towers are run offline by export.py,
so the container does not ship PyTorch.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODELS = ("two_tower", "recent", "popular")
FALLBACK = {"two_tower": "recent", "recent": "popular"}


def customer_key(customer_id: str) -> int | None:
    """Same key as export.customer_key(), or None if the id is not hexadecimal."""
    try:
        return int(customer_id[:16], 16) if len(customer_id) >= 16 else None
    except ValueError:
        return None


class Recommender:
    def __init__(self, artifact_dir: str | Path, index: str | None = None, hnsw_ef: int = 128):
        d = Path(artifact_dir)
        self.dir = d
        self.manifest = json.loads((d / "manifest.json").read_text())
        meta = json.loads((d / "articles.json").read_text(encoding="utf-8"))
        self.article_id, self.name = meta["article_id"], meta["name"]
        self.type, self.colour, self.group = meta["type"], meta["colour"], meta["group"]

        self.customer_keys = np.load(d / "customer_keys.npy")
        self.customer_rows = np.load(d / "customer_rows.npy")
        self.popular = np.load(d / "popular.npy")
        self.recent_indptr = np.load(d / "recent_indptr.npy")
        self.recent_items = np.load(d / "recent_items.npy")
        samples = d / "sample_customers.json"
        self.samples = json.loads(samples.read_text()) if samples.exists() else []

        self.index_kind = None
        self.tt_rows = self.tt_user_emb = self.index = None
        if (d / "tt_item_emb.npy").exists():
            self._load_two_tower(index or os.environ.get("RECSYS_INDEX", "flat"), hnsw_ef)

    def _load_two_tower(self, kind: str, hnsw_ef: int) -> None:
        import faiss

        items = np.ascontiguousarray(np.load(self.dir / "tt_item_emb.npy"), dtype=np.float32)
        self.tt_rows = np.load(self.dir / "tt_user_rows.npy")
        self.tt_user_emb = np.load(self.dir / "tt_user_emb.npy")
        dim = items.shape[1]
        if kind == "flat":  # exact inner product: same ranking as the offline evaluation
            index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":  # approximate, faster on large catalogues
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = hnsw_ef
        else:
            raise ValueError(f"index must be 'flat' or 'hnsw', got {kind!r}")
        # Row 0 is padding: index articles 1..n-1 and add 1 to every returned position.
        index.add(items[1:])
        self.index, self.index_kind = index, kind

    # ---------- lookups ----------

    @property
    def models(self) -> list[str]:
        return [m for m in MODELS if m != "two_tower" or self.index is not None]

    def customer_idx(self, customer_id: str) -> int | None:
        key = customer_key(customer_id)
        if key is None:
            return None
        pos = int(np.searchsorted(self.customer_keys, np.uint64(key)))
        if pos < len(self.customer_keys) and int(self.customer_keys[pos]) == key:
            return int(self.customer_rows[pos])
        return None

    def history(self, cidx: int | None) -> list[int]:
        """The customer's last distinct purchases, most recent first."""
        if cidx is None or cidx + 1 >= len(self.recent_indptr):
            return []
        return self.recent_items[self.recent_indptr[cidx]:self.recent_indptr[cidx + 1]].tolist()

    def _user_vector(self, cidx: int | None) -> np.ndarray | None:
        if cidx is None or self.tt_rows is None:
            return None
        pos = int(np.searchsorted(self.tt_rows, cidx))
        if pos < len(self.tt_rows) and int(self.tt_rows[pos]) == cidx:
            return self.tt_user_emb[pos].astype(np.float32)[None, :]
        return None

    # ---------- models ----------

    def _popular(self, k: int, exclude: set[int] = frozenset()) -> list[int]:
        out = []
        for a in self.popular.tolist():
            if len(out) == k:
                break
            if a not in exclude:
                out.append(a)
        return out

    def _recent(self, cidx: int | None, k: int) -> list[int] | None:
        own = self.history(cidx)[:k]
        if not own:
            return None
        return own + self._popular(k - len(own), exclude=set(own))

    def _two_tower(self, cidx: int | None, k: int) -> tuple[list[int], list[float]] | None:
        vec = self._user_vector(cidx)
        if vec is None or self.index is None:
            return None
        scores, pos = self.index.search(vec, k)
        keep = pos[0] >= 0
        return (pos[0][keep] + 1).tolist(), scores[0][keep].tolist()

    def recommend(self, cidx: int | None, k: int = 12, model: str = "two_tower") -> dict:
        """Top-k article_idx from `model`, falling back two_tower -> recent -> popular."""
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {model!r}")
        tried = model
        while True:
            scores = None
            if tried == "two_tower":
                got = self._two_tower(cidx, k)
                items, scores = got if got else (None, None)
            elif tried == "recent":
                items = self._recent(cidx, k)
            else:
                items = self._popular(k)
            if items is not None:
                return {"model": model, "served_by": tried, "items": items, "scores": scores}
            tried = FALLBACK[tried]

    def describe(self, article_idx: int) -> dict:
        return {
            "article_id": self.article_id[article_idx],
            "name": self.name[article_idx],
            "type": self.type[article_idx],
            "colour": self.colour[article_idx],
            "group": self.group[article_idx],
        }
