"""Turn the run logs into the result table and the cold-start figure.

    python -m src.evaluation.plots                  # runs/eval/full -> report/
    python -m src.evaluation.plots --variant dev    # same, file names end in _dev

Reads runs/eval/<variant>/val/ and test/ (if present) and writes only
report/tables/eval_results.{tex,md} and report/figures/eval_cold_start.png.
The figure shows MAP@12 for one split: val, unless there are only test runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # team_04/
VARIANTS = ("full", "dev")
SPLITS = ("val", "test")
# these come first, in this order; all other runs follow alphabetically
BASELINE_ORDER = ("popularity_1w", "popularity_26w", "recent")
KEYS = ("model_name", "stage", "split", "data_variant", "n_users", "n_target_pairs", "overall", "slices")

# categorical colours in their fixed order; their number limits the runs in the figure
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# (slice, group, label) of each group of bars
ACTIVITY_GROUPS = tuple(("activity_bucket", b, b) for b in ("0", "1-4", "5-19", "20+"))
COLD_GROUPS = (
    ("is_cold_user", "true", "cold\nall history"),
    ("is_cold_user", "false", "warm\nall history"),
    ("is_cold_user_window", "true", "cold\nwindow"),
    ("is_cold_user_window", "false", "warm\nwindow"),
)


def load_runs(runs_dir: Path, variant: str, split: str | None = None) -> list[dict]:
    """The run logs of a variant, checked, ordered by split and then model.

    Raises ValueError if there are none, a log is broken or in the wrong folder,
    or two runs of a split were scored on different numbers of users or pairs.
    """
    folders = [Path(runs_dir) / variant / s for s in ((split,) if split else SPLITS)]
    runs = []
    for folder in folders:
        found = []
        for path in sorted(folder.glob("*.json")):
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} is not valid JSON: {error}") from error
            missing = [key for key in KEYS if key not in run]
            if missing:
                raise ValueError(f"{path} lacks the key(s) {missing}")
            if (run["data_variant"], run["split"]) != (variant, folder.name):
                raise ValueError(f"{path} holds a {run['data_variant']}/{run['split']} run")
            found.append(run)
        if len({(r["n_users"], r["n_target_pairs"]) for r in found}) > 1:
            raise ValueError(f"runs in {folder} differ in n_users or n_target_pairs: rerun the older ones")
        runs += sorted(found, key=_order)
    if not runs:
        looked = ", ".join(str(f) for f in folders)
        raise ValueError(f"no run logs (*.json) in {looked}: run src.evaluation.evaluate first")
    return runs


def _order(run: dict) -> tuple[int, str]:
    name = run["model_name"]
    return (BASELINE_ORDER.index(name) if name in BASELINE_ORDER else len(BASELINE_ORDER), name)


def _metrics(runs: list[dict]) -> list[str]:
    """MAP, NDCG and every Recall@K that any run has. Other keys are never shown."""
    ks = {int(key[7:]) for run in runs for key in run["overall"] if key.startswith("recall@")}
    return ["map@12", "ndcg@12", *(f"recall@{k}" for k in sorted(ks))]


def _number(value: float | None) -> str:
    return "--" if value is None else f"{value:.5f}"


def _title(metric: str) -> str:
    name, k = metric.split("@")
    return {"map": "MAP", "ndcg": "NDCG", "recall": "Recall"}[name] + "@" + k


def _md_table(header: list[str], rows: list[list[str]], n_text: int) -> list[str]:
    align = ["---"] * n_text + ["---:"] * (len(header) - n_text)
    return ["| " + " | ".join(cells) + " |" for cells in (header, align, *rows)]


def markdown_table(runs: list[dict], variant: str) -> str:
    """Ranking metrics per run, then MAP@12 per user group (the figure's numbers)."""
    metrics = _metrics(runs)
    lines = ["# Evaluation results", ""]
    if variant == "dev":
        lines += ["**Dev sample: for debugging only, never report these numbers.**", ""]
    header = ["Model", "Split", "Stage", "Users", *map(_title, metrics)]
    rows = [
        [r["model_name"], r["split"], r["stage"], f"{r['n_users']:,}", *(_number(r["overall"].get(m)) for m in metrics)]
        for r in runs
    ]
    lines += _md_table(header, rows, 3)

    lines += ["", "## MAP@12 by user group", ""]
    groups = ACTIVITY_GROUPS + COLD_GROUPS
    header = ["Model", "Split", *(f"{name}={group}" for name, group, _ in groups)]
    rows = [
        [r["model_name"], r["split"],
         *(f"{_number(r['slices'][s][g]['map@12'])} (n={r['slices'][s][g]['n']:,})" for s, g, _ in groups)]
        for r in runs
    ]
    lines += _md_table(header, rows, 2)
    return "\n".join(lines) + "\n"


def latex_table(runs: list[dict], variant: str) -> str:
    def escape(text: str) -> str:
        return text.replace("_", r"\_")

    metrics = _metrics(runs)
    caption = "Ranking metrics over all target users."
    if variant == "dev":
        caption = "DEV SAMPLE, not for reporting. " + caption
    header = " & ".join(["Model", "Split", *map(_title, metrics)])
    lines = [
        r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", r"\label{tab:eval_results}", r"\small",
        rf"\begin{{tabular}}{{ll{'r' * len(metrics)}}}", r"\hline", header + r" \\", r"\hline",
    ]
    for run in runs:
        cells = [escape(run["model_name"]), run["split"], *(_number(run["overall"].get(m)) for m in metrics)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def cold_start_figure(runs: list[dict], variant: str, path: Path) -> None:
    """Grouped bars of MAP@12: activity buckets left, cold and warm users right.

    `runs` are the runs of one split, at most len(COLORS).
    """
    import matplotlib

    matplotlib.use("Agg")  # no window, also on Windows and in CI
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, facecolor="white")
    width = 0.8 / len(runs)
    for ax, groups, title in zip(axes, (ACTIVITY_GROUPS, COLD_GROUPS), ("Past purchases", "Cold and warm users")):
        for i, run in enumerate(runs):
            values = [run["slices"][s][g]["map@12"] or 0.0 for s, g, _ in groups]
            offset = (i - (len(runs) - 1) / 2) * width
            ax.bar([x + offset for x in range(len(groups))], values, width, label=run["model_name"],
                   color=COLORS[i], edgecolor="white", linewidth=1)
        labels = [f"{label}\nn={runs[0]['slices'][s][g]['n']:,}" for s, g, label in groups]
        ax.set_xticks(range(len(groups)), labels)
        ax.set_title(title, color=INK, fontsize=10)
        ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_ylabel("MAP@12", color=INK_SOFT)
    axes[0].set_ylim(bottom=0)

    note = " - DEV SAMPLE, not for reporting" if variant == "dev" else ""
    fig.suptitle(f"MAP@12 by user group ({runs[0]['split']} split){note}", color=INK, fontsize=11)
    if len(runs) > 1:
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncols=4, frameon=False, fontsize=8, labelcolor=INK_SOFT)
    rows = (len(runs) + 3) // 4
    fig.tight_layout(rect=(0, 0.05 * rows if len(runs) > 1 else 0, 1, 1))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_outputs(runs_dir: Path, report_dir: Path, variant: str = "full", split: str | None = None) -> list[Path]:
    """Write the two tables and the figure; dev files get a _dev suffix."""
    runs = load_runs(runs_dir, variant, split)
    plotted = [r for r in runs if r["split"] == runs[0]["split"]]  # val comes first
    if len(plotted) > len(COLORS):  # checked before anything is written
        raise ValueError(f"the figure holds at most {len(COLORS)} runs, {runs[0]['split']} has {len(plotted)}")

    suffix = "" if variant == "full" else "_dev"
    tables, figures = Path(report_dir) / "tables", Path(report_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    tex = tables / f"eval_results{suffix}.tex"
    md = tables / f"eval_results{suffix}.md"
    png = figures / f"eval_cold_start{suffix}.png"
    cold_start_figure(plotted, variant, png)
    tex.write_text(latex_table(runs, variant), encoding="utf-8")
    md.write_text(markdown_table(runs, variant), encoding="utf-8")
    return [tex, md, png]


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(
        prog="python -m src.evaluation.plots",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--variant", choices=VARIANTS, default="full", help="default: full")
    ap.add_argument("--split", choices=SPLITS, help="only this split (default: val, and test if present)")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "eval", help="default: runs/eval")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "report", help="default: report")
    args = ap.parse_args(argv)
    try:
        written = build_outputs(args.runs_dir, args.report_dir, args.variant, args.split)
    except ValueError as error:
        ap.error(str(error))
    for path in written:
        print(f"saved {path}")
    return written


if __name__ == "__main__":
    main()
