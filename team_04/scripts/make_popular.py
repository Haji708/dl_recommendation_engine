"""Son 7 gündə ən çox alınan 100 məhsulu src/serving/popular.json faylına yazır.

İşə salmaq (team_04 qovluğunda): python scripts/make_popular.py
"""
import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = date(2020, 9, 23)  # configs/data.yaml-dakı "serve" tarixi

top = (
    pl.scan_csv(ROOT / "data/raw/transactions_train.csv", schema_overrides={"article_id": pl.String})
    .select("t_dat", "article_id")
    .with_columns(pl.col("t_dat").str.to_date())
    .filter((pl.col("t_dat") >= CUTOFF - timedelta(days=7)) & (pl.col("t_dat") < CUTOFF))
    .group_by("article_id")
    .len()
    .sort(["len", "article_id"], descending=[True, False])
    .head(100)
    .collect()
)
articles = pl.read_csv(ROOT / "data/raw/articles.csv", schema_overrides={"article_id": pl.String})
items = top.join(articles, on="article_id", how="left", maintain_order="left").select(
    "article_id",
    pl.col("prod_name").alias("name"),
    pl.col("product_type_name").alias("type"),
    pl.col("colour_group_name").alias("colour"),
)

out = ROOT / "src/serving/popular.json"
out.write_text(json.dumps(items.to_dicts(), ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{items.height} məhsul yazıldı: {out}")
print(items.head(5))
