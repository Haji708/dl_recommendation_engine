from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

app = FastAPI(title="Fashion Recommender (demo)")

# Saxta siyahı. Sonra real H&M article_id-ləri və modellər bunu əvəz edəcək.
POPULAR_ITEMS = [f"mehsul_{i}" for i in range(1, 101)]


@app.get("/")
def demo():
    """Demo ekranı."""
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
def health():
    """Server işləyirmi?"""
    return {"status": "ok"}


@app.get("/recommend")
def recommend(user_id: str, k: int = Query(12, ge=1, le=100)):
    """Müştəri üçün k məhsul qaytarır. Hələlik hamıya eyni populyar siyahı."""
    return {"user_id": user_id, "model": "popularity", "items": POPULAR_ITEMS[:k]}
