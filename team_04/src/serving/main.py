"""Recommendation API and demo page.

    uvicorn src.serving.main:app            # from team_04/, after `make serve-export`

Environment:
    RECSYS_SERVING_DIR    artifact folder (default artifacts/serving)
    RECSYS_DEFAULT_MODEL  two_tower | recent | popular (default: two_tower if exported, else recent)
    RECSYS_INDEX          flat (exact, default) | hnsw (approximate)
"""
from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .recommender import MODELS, Recommender

ROOT = Path(__file__).resolve().parents[2]  # team_04/
DEFAULT_DIR = ROOT / "artifacts" / "serving"


def peak_rss_mb() -> float:
    """Peak resident memory of this process (ru_maxrss is bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)


def create_app(artifact_dir: str | Path | None = None) -> FastAPI:
    artifact_dir = Path(artifact_dir or os.environ.get("RECSYS_SERVING_DIR", DEFAULT_DIR))
    t0 = time.perf_counter()
    rec = Recommender(artifact_dir) if (artifact_dir / "manifest.json").exists() else None
    load_s = round(time.perf_counter() - t0, 2)
    default = os.environ.get("RECSYS_DEFAULT_MODEL") or (
        "two_tower" if rec is not None and "two_tower" in rec.models else "recent")

    app = FastAPI(title="Team 04 Fashion Recommender",
                  description="Two-stage H&M recommender: two-tower retrieval with recent/popular fallback.")

    def need_rec() -> Recommender:
        if rec is None:
            raise HTTPException(503, f"no serving artifacts in {artifact_dir}: run `make serve-export`")
        return rec

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/health")
    def health():
        return {
            "status": "ok" if rec is not None else "no_artifacts",
            "models": rec.models if rec else [],
            "default_model": default,
            "index": rec.index_kind if rec else None,
            "startup_seconds": load_s,
            "peak_rss_mb": peak_rss_mb(),
            "manifest": rec.manifest if rec else None,
        }

    @app.get("/customers/sample")
    def sample_customers():
        """Real customer_ids with a purchase history, for the demo."""
        return {"customer_ids": need_rec().samples}

    @app.get("/recommend")
    def recommend(
        customer_id: str = Query(..., description="hashed H&M customer_id; unknown ids get popular items"),
        k: int = Query(12, ge=1, le=100),
        model: str | None = Query(None, description=f"one of {', '.join(MODELS)}"),
    ):
        r = need_rec()
        model = model or default
        if model not in r.models:
            raise HTTPException(422, f"model must be one of {r.models}")
        start = time.perf_counter()
        cidx = r.customer_idx(customer_id)
        out = r.recommend(cidx, k, model)
        took_ms = (time.perf_counter() - start) * 1000
        return {
            "customer_id": customer_id,
            "known_customer": cidx is not None,
            "model": out["model"],
            "served_by": out["served_by"],
            "items": [r.article_id[a] for a in out["items"]],
            "details": [r.describe(a) for a in out["items"]],
            "scores": out["scores"],
            "history": [r.describe(a) for a in r.history(cidx)],
            "took_ms": round(took_ms, 3),
        }

    return app


app = create_app()
