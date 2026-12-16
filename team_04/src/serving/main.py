import json
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

app = FastAPI(title="Fashion Recommender (demo)")

# scripts/make_popular.py ilə yaradılır. Fayl yoxdursa, saxta siyahı işlədilir.
POPULAR_FILE = Path(__file__).with_name("popular.json")
if POPULAR_FILE.exists():
    POPULAR = json.loads(POPULAR_FILE.read_text(encoding="utf-8"))
    MODEL = "popularity"
else:
    POPULAR = [{"article_id": f"mehsul_{i}", "name": f"mehsul_{i}", "type": "", "colour": ""} for i in range(1, 101)]
    MODEL = "placeholder"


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
    top = POPULAR[:k]
    return {"user_id": user_id, "model": MODEL, "items": [p["article_id"] for p in top], "details": top}
