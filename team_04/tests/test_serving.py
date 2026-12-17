"""Serving tests on the synthetic dataset of test_data.py (no real data, a few seconds).

    python -m pytest -q tests/test_serving.py

1. export -> Recommender serves exactly the evaluated baselines (PopularityBaseline, RecentPurchaseBaseline).
2. The two-tower path returns the exact inner-product top-k and never the padding article.
3. The API: known and unknown customers, fallbacks, input validation, missing artifacts.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.data import api
from src.data.build import run as build_data
from src.evaluation.baselines import PopularityBaseline, RecentPurchaseBaseline
from src.serving import export
from src.serving.main import create_app
from src.serving.recommender import Recommender
from tests.test_data import cid, make_cfg, make_raw

DIM = 8


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("serve")
    make_raw(tmp / "raw")
    cfg = make_cfg(tmp)
    build_data(cfg, "full")
    out = tmp / "artifacts"
    export.run(out, "serve", "full", steps=("base",), cfg=cfg)
    return out, cfg


@pytest.fixture(scope="module")
def with_two_tower(served, tmp_path_factory):
    """The base artifacts plus random two-tower vectors for half of the customers."""
    base, _ = served
    out = tmp_path_factory.mktemp("tt") / "artifacts"
    out.mkdir()
    for f in base.iterdir():
        (out / f.name).write_bytes(f.read_bytes())
    rng = np.random.default_rng(0)
    n_items = json.loads((out / "manifest.json").read_text())["base"]["n_items"]
    items = rng.normal(size=(n_items, DIM)).astype(np.float32)
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    items[0] = 0.0
    rows = np.arange(1, 60, 2, dtype=np.int32)  # odd customer_idx only
    users = rng.normal(size=(len(rows), DIM)).astype(np.float16)
    np.save(out / "tt_item_emb.npy", items)
    np.save(out / "tt_user_rows.npy", rows)
    np.save(out / "tt_user_emb.npy", users)
    return out


def test_served_baselines_equal_evaluated_ones(served):
    out, cfg = served
    rec = Recommender(out)
    pop = PopularityBaseline("1w").fit(items=api.load_item_features("serve", "full", cfg))
    seqs = api.load_user_sequences("serve", "full", cfg)
    cmap, _ = api.load_maps("full", cfg)
    users = cmap["customer_idx"].to_list()
    want = RecentPurchaseBaseline(pop).predict(users, seqs, n=12)

    assert rec.popular.tolist() == pop.top(export.N_POPULAR)
    assert rec._popular(12) == pop.top(12)
    for u in users:
        got = rec.recommend(u, 12, "recent")
        assert got["items"] == want[u]
        assert got["served_by"] == ("recent" if rec.history(u) else "popular")


def test_customer_lookup(served):
    out, cfg = served
    rec = Recommender(out)
    cmap, _ = api.load_maps("full", cfg)
    for customer_id, idx in zip(cmap["customer_id"].to_list(), cmap["customer_idx"].to_list()):
        assert rec.customer_idx(customer_id) == idx
    assert rec.customer_idx(cid(10_000)) is None  # a hash the shop has never seen
    assert rec.customer_idx("not-hex-at-all-and-long-enough") is None
    assert rec.customer_idx("") is None


def test_articles_and_samples(served):
    out, cfg = served
    rec = Recommender(out)
    _, amap = api.load_maps("full", cfg)
    for article_id, idx in zip(amap["article_id"].to_list(), amap["article_idx"].to_list()):
        assert rec.describe(idx)["article_id"] == article_id
    assert rec.samples and all(rec.history(rec.customer_idx(c)) for c in rec.samples)


@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_two_tower_is_exact_top_k(with_two_tower, index):
    rec = Recommender(with_two_tower, index=index)
    items = np.load(with_two_tower / "tt_item_emb.npy")
    k = 10
    for pos, cidx in enumerate(rec.tt_rows.tolist()):
        got = rec.recommend(cidx, k, "two_tower")
        assert got["served_by"] == "two_tower"
        assert 0 not in got["items"]
        scores = items[1:] @ rec.tt_user_emb[pos].astype(np.float32)
        want = (np.argsort(-scores, kind="stable")[:k] + 1).tolist()
        assert set(got["items"]) == set(want)  # ties may swap places, the set may not change
        assert got["scores"] == sorted(got["scores"], reverse=True)


def test_two_tower_falls_back(with_two_tower):
    rec = Recommender(with_two_tower)
    assert rec.models == ["two_tower", "recent", "popular"]
    no_vector = next(c for c in range(2, 60, 2) if rec.history(c))  # even idx: no vector, has history
    assert rec.recommend(no_vector, 12, "two_tower")["served_by"] == "recent"
    assert rec.recommend(None, 12, "two_tower")["served_by"] == "popular"


def test_api(with_two_tower):
    client = TestClient(create_app(with_two_tower))
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["default_model"] == "two_tower"

    known = client.get("/customers/sample").json()["customer_ids"][0]
    r = client.get("/recommend", params={"customer_id": known, "k": 5, "model": "recent"})
    assert r.status_code == 200
    body = r.json()
    assert body["known_customer"] and body["served_by"] == "recent"
    assert len(body["items"]) == len(body["details"]) == 5
    assert body["history"] and body["items"][0] == body["history"][0]["article_id"]

    cold = client.get("/recommend", params={"customer_id": cid(10_000)}).json()
    assert not cold["known_customer"] and cold["served_by"] == "popular" and not cold["history"]

    assert client.get("/recommend", params={"customer_id": known, "model": "nope"}).status_code == 422
    assert client.get("/recommend", params={"customer_id": known, "k": 0}).status_code == 422
    assert client.get("/recommend", params={"customer_id": known, "k": 101}).status_code == 422
    assert client.get("/recommend").status_code == 422
    assert client.get("/").status_code == 200


def test_api_without_artifacts(tmp_path):
    client = TestClient(create_app(tmp_path / "missing"))
    assert client.get("/health").json()["status"] == "no_artifacts"
    assert client.get("/recommend", params={"customer_id": "x"}).status_code == 503
