"""Dataset statistics, figures and the split-size table for the paper.

    python -m src.data.eda --variant full

Writes:
  report/figures/data_weekly_transactions.png
  report/figures/data_item_popularity.png
  report/figures/data_purchases_per_customer.png
  report/tables/split_sizes.md and split_sizes.tex
  runs/data/data_stats.json
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from . import api  # noqa: E402
from .config import ROOT, Paths, collect, load_config  # noqa: E402


def repurchase_rate(split: str, variant: str, cfg: dict) -> float:
    """Share of target (customer, article) pairs the customer had already bought before."""
    pairs = api.load_target_pairs(split, variant, cfg)
    # semi-join first: only past purchases of the target pairs, not all ~27M unique pairs
    seen = collect(
        api.load_history(split, variant, cfg, history_weeks=None, lazy=True)
        .join(pairs.lazy().select("customer_idx", "article_idx"), on=["customer_idx", "article_idx"], how="semi")
        .select("customer_idx", "article_idx").unique().with_columns(pl.lit(True).alias("seen"))
    )
    j = pairs.join(seen, on=["customer_idx", "article_idx"], how="left")
    return round(100 * j["seen"].fill_null(False).mean(), 2) if j.height else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "dev"], default="full")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg, variant = load_config(args.config), args.variant
    P = Paths(cfg, variant)

    fig_dir, tab_dir, run_dir = ROOT / "report" / "figures", ROOT / "report" / "tables", ROOT / "runs" / "data"
    for d in (fig_dir, tab_dir, run_dir):
        d.mkdir(parents=True, exist_ok=True)
    sfx = "" if variant == "full" else "_dev"

    tx = api.load_transactions(variant, cfg)
    meta = json.loads((P.interim / "meta.json").read_text())

    # weekly volume
    # weeks aligned with the splits: Wednesday -> Tuesday (2018-09-19 is a Wednesday)
    anchor = date(2018, 9, 19)
    weekly = collect(
        tx.group_by(((pl.col("t_dat") - pl.lit(anchor)).dt.total_days() // 7).alias("w")).agg(pl.len().alias("n"))
    ).sort("w")
    weekly = weekly.with_columns((pl.lit(anchor) + pl.duration(days=pl.col("w") * 7)).alias("week"))
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(weekly["week"].to_list(), weekly["n"].to_list())
    for name, c in cfg["splits"].items():
        ax.axvline(c, ls="--", lw=0.8, color="grey")
        ax.text(c, ax.get_ylim()[1] * 0.95, name, rotation=90, va="top", ha="right", fontsize=7)
    ax.set_xlabel("week"); ax.set_ylabel("transactions"); ax.set_title("Weekly transactions")
    fig.tight_layout(); fig.savefig(fig_dir / f"data_weekly_transactions{sfx}.png", dpi=200); plt.close(fig)

    # item popularity long tail
    pop = collect(tx.group_by("article_idx").agg(pl.len().alias("n"))).sort("n", descending=True)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.loglog(range(1, pop.height + 1), pop["n"].to_list())
    ax.set_xlabel("article rank"); ax.set_ylabel("purchases"); ax.set_title("Item popularity (log-log)")
    fig.tight_layout(); fig.savefig(fig_dir / f"data_item_popularity{sfx}.png", dpi=200); plt.close(fig)
    top1pct = pop.head(max(1, pop.height // 100))["n"].sum() / pop["n"].sum()

    # purchases per customer
    per_c = collect(tx.group_by("customer_idx").agg(pl.len().alias("n")))["n"]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.hist(per_c.clip(upper_bound=200).to_list(), bins=100, log=True)
    ax.set_xlabel("purchases per customer (clipped at 200)"); ax.set_ylabel("customers (log)")
    ax.set_title("Customer activity")
    fig.tight_layout(); fig.savefig(fig_dir / f"data_purchases_per_customer{sfx}.png", dpi=200); plt.close(fig)

    # split table
    rows = []
    for name in cfg["splits"]:
        info = api.load_split_info(name, variant, cfg)
        hist = collect(api.load_history(name, variant, cfg, lazy=True).select(
            pl.len().alias("n_tx"), pl.col("customer_idx").n_unique().alias("n_users"),
            pl.col("article_idx").n_unique().alias("n_items"))).row(0, named=True)
        rows.append({
            "split": name, "target_week": f"{info['cutoff']} .. {info['target_end_exclusive']} (excl.)",
            "history_tx": hist["n_tx"], "history_users": hist["n_users"], "history_items": hist["n_items"],
            "target_customers": info["n_target_customers"], "target_pairs": info["n_target_pairs"],
            "cold_users_pct": info["pct_cold_users"], "cold_item_pairs_pct": info["pct_cold_item_pairs"],
            "cold_users_window_pct": info["pct_cold_users_window"],
            "repurchase_pct": repurchase_rate(name, variant, cfg),
        })
    table = pl.DataFrame(rows)

    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in r) + " |" for r in table.iter_rows()]
    (tab_dir / f"split_sizes{sfx}.md").write_text("\n".join(md) + "\n")

    tex = [r"\begin{table}[t]", r"\centering", r"\caption{Time-based splits (history window: last "
           f"{cfg['history_weeks']} weeks)." + "}", r"\label{tab:splits}", r"\small",
           r"\begin{tabular}{lrrrrr}", r"\hline",
           r"Split & History tx & Target users & Target pairs & Cold users (\%) & Repurchase (\%) \\", r"\hline"]
    for r in rows:
        tex.append(f"{r['split'].replace('_', ' ')} & {r['history_tx']:,} & {r['target_customers']:,} & "
                   f"{r['target_pairs']:,} & {r['cold_users_pct']} & {r['repurchase_pct']} \\\\")
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (tab_dir / f"split_sizes{sfx}.tex").write_text("\n".join(tex) + "\n")

    stats = {**meta, "top1pct_items_share_of_purchases": round(float(top1pct), 4),
             "median_purchases_per_customer": float(per_c.median()), "splits": rows}
    (run_dir / f"data_stats{sfx}.json").write_text(json.dumps(stats, indent=2, default=str))
    print(table)


if __name__ == "__main__":
    main()
