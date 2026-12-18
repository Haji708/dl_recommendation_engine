"""Charts for the slides, read from the tracked run logs (run from team_04/).

    python presentation/make_figures.py      # -> presentation/figures/*.png

Inputs: runs/eval/full/val/*.json (baselines), runs/ranking/full/val/*.json (two-tower,
rerankers, blend). The candidate-pool recall comes from the output of
notebooks/ranking_merged.ipynb, which is not written to a run log.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "figures"
EVAL = ROOT / "runs" / "eval" / "full" / "val"
RANK = ROOT / "runs" / "ranking" / "full" / "val"

# validated categorical slots (light surface) + neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def map12(run: dict) -> float:
    return (run.get("overall") or run.get("metrics"))["map@12"]


def slices(run: dict) -> dict:
    s = run.get("slices") or run.get("user_slices")
    return {**{k: v["map@12"] for k, v in s["activity_bucket"].items()},
            "away": s["is_cold_user_window"]["true"]["map@12"]}


def results_chart() -> None:
    rows = [  # label, run, ours
        ("Popularity, 26 weeks", load(EVAL / "popularity_26w.json"), False),
        ("Popularity, last week", load(EVAL / "popularity_1w.json"), False),
        ("Two-tower alone (top 12)", load(RANK / "twotower_05268.json"), True),
        ("Recent purchases", load(EVAL / "recent.json"), False),
        ("Neural reranker (DIN + DCN-V2)", load(RANK / "neural_listnet.json"), True),
        ("LightGBM LambdaRank", load(RANK / "lgbm_lambdarank.json"), True),
        ("Blend (final model)", load(RANK / "blend_rrf_locked.json"), True),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    vals = [map12(r) for _, r, _ in rows]
    ax.barh(range(len(rows)), vals, height=0.62, color=[BLUE if o else GREY for *_, o in rows])
    for i, v in enumerate(vals):
        ax.text(v + 0.0004, i, f"{v:.4f}", va="center", fontsize=12, color=INK,
                fontweight="bold" if i == len(rows) - 1 else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("MAP@12 on the validation week (72,019 buyers)")
    ax.set_xlim(0, 0.036)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
              labels=["our models", "baselines"], loc="lower right", frameon=False, fontsize=12)
    fig.savefig(OUT / "results_map.png")
    plt.close(fig)


def pool_chart() -> None:
    # notebooks/ranking_merged.ipynb, cell 0 output: "Pool Recall — TwoTower@100: 0.05267 |
    # Fallback@100: 0.12617 | QuotaMerged@150: 0.14371"; top 12 from runs/ranking/.../twotower_05268.json
    tt12 = load(RANK / "twotower_05268.json")["metrics"]["recall@12"]
    rows = [("Two-tower\ntop 12", tt12), ("Two-tower\ntop 100", 0.05267),
            ("Heuristics\ntop 100", 0.12617), ("Heuristics 100\n+ two-tower 50", 0.14371)]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    colors = [GREY, GREY, GREY, BLUE]
    ax.bar(range(len(rows)), [v for _, v in rows], width=0.6, color=colors)
    for i, (_, v) in enumerate(rows):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=13, color=INK,
                fontweight="bold" if i == 3 else "normal")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=12)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("share of next week's purchases\nin the candidate pool")
    ax.set_ylim(0, 0.17)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "pool_recall.png")
    plt.close(fig)


def groups_chart() -> None:
    series = [("Blend (final model)", slices(load(RANK / "blend_rrf_locked.json")), BLUE),
              ("Recent purchases", slices(load(EVAL / "recent.json")), ORANGE),
              ("Popularity, last week", slices(load(EVAL / "popularity_1w.json")), AQUA)]
    groups = [("0", "no history"), ("1-4", "1–4"), ("5-19", "5–19"), ("20+", "20+"),
              ("away", "none in\n26 weeks")]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    w = 0.26
    for j, (name, vals, color) in enumerate(series):
        xs = [i + (j - 1) * (w + 0.02) for i in range(len(groups))]
        ax.bar(xs, [vals[g] for g, _ in groups], width=w, color=color, label=name)
    ax.set_xticks(range(len(groups)), [lbl for _, lbl in groups], fontsize=12.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("earlier purchases of the customer")
    ax.set_ylabel("MAP@12 (val)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=12, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
    fig.savefig(OUT / "groups_map.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    results_chart()
    pool_chart()
    groups_chart()
    print("written:", *sorted(p.name for p in OUT.glob("*.png")))
