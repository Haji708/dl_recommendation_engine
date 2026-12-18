"""Metrics, cold-start slice analysis, and LightGBM vs Neural comparison reports.

Usage (from team_04/):
    python -m src.ranking.compare --variant dev --split val
    python -m src.ranking.compare --variant full --split val

Reads run logs in runs/ranking/<variant>/<split>/*.json and writes:
  - report/tables/ranking_comparison.{md,tex}   (or *_dev.{md,tex} for dev)
  - report/figures/ranking_comparison.png       (or *_dev.png for dev)

Note: official team-wide tables still go through `src.evaluation.evaluate`. This
module gives self-contained, apples-to-apples ranking metrics, cold-start slices,
throughput stats, and LightGBM vs Neural overlap/blend checks.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.data.config import ROOT, VARIANTS, default_variant

from .config import RankingPaths, load_config
from .io import PAD

ACTIVITY_BUCKETS = ("0", "1-4", "5-19", "20+")
USER_SLICE_FLAGS = ("is_cold_user", "is_cold_user_window")


# ---------- exact ranking metrics (aligned with src.evaluation.metrics) ----------

def _dedupe_top_k(items: Sequence[int], k: int) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        if item == PAD or item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) == k:
            break
    return out


def _ap_at_k(top_items: list[int], relevant: set[int], k: int) -> float:
    hits = 0
    total = 0.0
    for rank_pos, item in enumerate(top_items, start=1):
        if item in relevant:
            hits += 1
            total += hits / rank_pos
    return total / min(len(relevant), k)


def _ndcg_at_k(top_items: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank_pos, item in enumerate(top_items, start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank_pos + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank_pos + 1) for rank_pos in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _recall_at_k(top_items: list[int], relevant: set[int]) -> float:
    hits = sum(1 for item in top_items if item in relevant)
    return hits / len(relevant)


def predictions_frame_to_dict(preds_df: pl.DataFrame) -> dict[int, list[int]]:
    """Convert a ranked prediction Parquet DataFrame into {customer_idx: [article_idx, ...]}."""
    if preds_df.height == 0:
        return {}

    ordered = preds_df.select("customer_idx", "article_idx", "rank").sort(["customer_idx", "rank"])
    grouped = ordered.group_by("customer_idx", maintain_order=True).agg(pl.col("article_idx"))
    users = grouped["customer_idx"].to_list()
    lists = grouped["article_idx"].to_list()
    return dict(zip(users, lists))


def evaluate_predictions(
    preds_df: pl.DataFrame,
    targets_df: pl.DataFrame,
    k: int = 12,
) -> dict[str, Any]:
    """Compute MAP@K, NDCG@K, and Recall@K over all rows of `targets_df`."""
    pred_map = predictions_frame_to_dict(preds_df)
    target_users = targets_df["customer_idx"].to_list()
    target_articles = targets_df["articles"].to_list()

    ap_scores: list[float] = []
    ndcg_scores: list[float] = []
    recall_scores: list[float] = []
    n_covered = 0

    for user_id, raw_items in zip(target_users, target_articles):
        relevant = set(raw_items) - {PAD}
        if not relevant:
            continue
        user_preds = pred_map.get(user_id, [])
        if user_preds:
            n_covered += 1
        top_items = _dedupe_top_k(user_preds, k)
        ap_scores.append(_ap_at_k(top_items, relevant, k))
        ndcg_scores.append(_ndcg_at_k(top_items, relevant, k))
        recall_scores.append(_recall_at_k(top_items, relevant))

    n_users = len(ap_scores)
    if n_users == 0:
        raise ValueError("targets_df has no user with a non-empty ground-truth article list")

    return {
        "n_users": n_users,
        "n_users_with_preds": n_covered,
        f"map@{k}": math.fsum(ap_scores) / n_users,
        f"ndcg@{k}": math.fsum(ndcg_scores) / n_users,
        f"recall@{k}": math.fsum(recall_scores) / n_users,
    }


def _score_user_subset(
    pred_map: Mapping[int, Sequence[int]],
    truth_map: Mapping[int, set[int]],
    group_users: Iterable[int],
    k: int,
) -> dict[str, Any]:
    valid_users = [u for u in group_users if truth_map.get(u)]
    n_users = len(valid_users)
    n_pairs = sum(len(truth_map[u]) for u in valid_users)

    if n_users == 0:
        return {
            "n": 0,
            "n_pairs": 0,
            f"map@{k}": None,
            f"ndcg@{k}": None,
            f"recall@{k}": None,
        }

    ap_sum = 0.0
    ndcg_sum = 0.0
    recall_sum = 0.0
    for user_id in valid_users:
        relevant = truth_map[user_id]
        top_items = _dedupe_top_k(pred_map.get(user_id, ()), k)
        ap_sum += _ap_at_k(top_items, relevant, k)
        ndcg_sum += _ndcg_at_k(top_items, relevant, k)
        recall_sum += _recall_at_k(top_items, relevant)

    return {
        "n": n_users,
        "n_pairs": n_pairs,
        f"map@{k}": ap_sum / n_users,
        f"ndcg@{k}": ndcg_sum / n_users,
        f"recall@{k}": recall_sum / n_users,
    }


def evaluate_user_slices(
    preds_df: pl.DataFrame,
    targets_df: pl.DataFrame,
    k: int = 12,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute MAP@K, NDCG@K, and Recall@K across activity buckets and cold-start flags."""
    pred_map = predictions_frame_to_dict(preds_df)
    users = targets_df["customer_idx"].to_list()
    truth_map = {
        u: set(arts) - {PAD}
        for u, arts in zip(users, targets_df["articles"].to_list())
    }

    result: dict[str, dict[str, dict[str, Any]]] = {"activity_bucket": {}}
    buckets = targets_df["activity_bucket"].to_list()
    for bucket in ACTIVITY_BUCKETS:
        bucket_users = [u for u, b in zip(users, buckets) if b == bucket]
        result["activity_bucket"][bucket] = _score_user_subset(pred_map, truth_map, bucket_users, k)

    for flag in USER_SLICE_FLAGS:
        if flag not in targets_df.columns:
            continue
        flag_vals = [str(bool(v)).lower() for v in targets_df[flag].to_list()]
        result[flag] = {}
        for value in ("true", "false"):
            flag_users = [u for u, v in zip(users, flag_vals) if v == value]
            result[flag][value] = _score_user_subset(pred_map, truth_map, flag_users, k)

    return result


# ---------- pairwise agreement between two models ----------

def top_k_overlap(
    preds_a: pl.DataFrame,
    preds_b: pl.DataFrame,
    k: int = 12,
) -> dict[str, float]:
    """Measure how much two rerankers agree on each user's top-K recommendations."""
    map_a = predictions_frame_to_dict(preds_a)
    map_b = predictions_frame_to_dict(preds_b)
    common_users = sorted(set(map_a) & set(map_b))

    if not common_users:
        return {"n_users": 0.0, "mean_jaccard@12": 0.0, "mean_overlap_rate@12": 0.0, "top1_agreement": 0.0}

    jaccards: list[float] = []
    overlap_rates: list[float] = []
    top1_matches = 0

    for user_id in common_users:
        list_a = _dedupe_top_k(map_a[user_id], k)
        list_b = _dedupe_top_k(map_b[user_id], k)
        set_a = set(list_a)
        set_b = set(list_b)
        inter = len(set_a & set_b)
        union = len(set_a | set_b)
        denom = min(len(set_a), len(set_b))

        jaccards.append(inter / union if union > 0 else 0.0)
        overlap_rates.append(inter / denom if denom > 0 else 0.0)
        if list_a and list_b and list_a[0] == list_b[0]:
            top1_matches += 1

    n_users = len(common_users)
    return {
        "n_users": float(n_users),
        f"mean_jaccard@{k}": float(np.mean(jaccards)),
        f"mean_overlap_rate@{k}": float(np.mean(overlap_rates)),
        "top1_agreement": top1_matches / n_users,
    }


# ---------- loading runs and formatting report artifacts ----------

def load_run_logs(runs_dir: Path) -> list[dict[str, Any]]:
    """Read all tracked ranking run JSON files inside `runs_dir`."""
    if not runs_dir.exists():
        return []

    records: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        if path.name.startswith("comparison"):
            continue
        data = json.loads(path.read_text())
        if "metrics" in data and "run_name" in data:
            records.append(data)

    # Sort best MAP@12 first, then alphabetically by run name.
    records.sort(
        key=lambda r: (-float(r["metrics"].get("map@12", 0.0)), str(r["run_name"]))
    )
    return records


def _fmt_metric(val: float | None) -> str:
    if val is None:
        return "--"
    return f"{val:.5f}"


def _fmt_seconds(val: float | None) -> str:
    if val is None:
        return "--"
    return f"{val:.1f}"


def format_markdown_report(
    runs: list[dict[str, Any]],
    split: str,
    overlaps: list[dict[str, Any]] | None = None,
) -> str:
    """Render Markdown comparison tables (overall + activity/cold-start slices)."""
    lines: list[str] = [
        f"# Ranking Comparison ({split})",
        "",
        "| Run | Family | Objective / Loss | MAP@12 | NDCG@12 | Recall@12 | Train (s) | Predict (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for run in runs:
        m = run["metrics"]
        t = run.get("timings", {})
        lines.append(
            f"| {run['run_name']} | {run['model_family']} | {run['objective_or_loss']} "
            f"| {_fmt_metric(m.get('map@12'))} | {_fmt_metric(m.get('ndcg@12'))} "
            f"| {_fmt_metric(m.get('recall@12'))} | {_fmt_seconds(t.get('train_sec'))} "
            f"| {_fmt_seconds(t.get('predict_sec'))} |"
        )

    lines.extend([
        "",
        "## MAP@12 by User Activity & Cold-Start Slice",
        "",
        "| Run | 0 (cold) | 1-4 | 5-19 | 20+ | is_cold_user=true | is_cold_user=false |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for run in runs:
        slices = run.get("slices", {})
        act = slices.get("activity_bucket", {})
        cold = slices.get("is_cold_user", {})
        cells = [
            _fmt_metric(act.get(b, {}).get("map@12")) for b in ACTIVITY_BUCKETS
        ] + [
            _fmt_metric(cold.get("true", {}).get("map@12")),
            _fmt_metric(cold.get("false", {}).get("map@12")),
        ]
        lines.append(f"| {run['run_name']} | " + " | ".join(cells) + " |")

    if overlaps:
        lines.extend([
            "",
            "## Top-12 Agreement (LightGBM vs Neural)",
            "",
            "| Model A | Model B | Users | Mean Jaccard@12 | Overlap@12 | Top-1 Agreement |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for ov in overlaps:
            lines.append(
                f"| {ov['model_a']} | {ov['model_b']} | {int(ov['n_users']):,} "
                f"| {ov['mean_jaccard@12']:.4f} | {ov['mean_overlap_rate@12']:.4f} "
                f"| {ov['top1_agreement']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def _tex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def format_latex_table(runs: list[dict[str, Any]], split: str) -> str:
    """Render a paper-ready LaTeX table of overall LightGBM vs Neural metrics."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Stage-2 reranking comparison on the \texttt{{{_tex_escape(split)}}} split.}}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Run & Family & Loss / Obj & MAP@12 & NDCG@12 & Recall@12 & Train (s) & Predict (s) \\",
        r"\midrule",
    ]
    for run in runs:
        m = run["metrics"]
        t = run.get("timings", {})
        lines.append(
            f"{_tex_escape(run['run_name'])} & {_tex_escape(run['model_family'])} & "
            f"{_tex_escape(run['objective_or_loss'])} & {_fmt_metric(m.get('map@12'))} & "
            f"{_fmt_metric(m.get('ndcg@12'))} & {_fmt_metric(m.get('recall@12'))} & "
            f"{_fmt_seconds(t.get('train_sec'))} & {_fmt_seconds(t.get('predict_sec'))} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def plot_comparison(runs: list[dict[str, Any]], split: str, out_path: Path) -> Path:
    """Plot overall MAP@12 / NDCG@12 and MAP@12 across activity buckets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left panel: overall MAP@12 and NDCG@12 per run.
    names = [r["run_name"] for r in runs]
    maps = [float(r["metrics"].get("map@12", 0.0)) for r in runs]
    ndcgs = [float(r["metrics"].get("ndcg@12", 0.0)) for r in runs]

    x = np.arange(len(names))
    width = 0.36
    axes[0].bar(x - width / 2, maps, width=width, label="MAP@12")
    axes[0].bar(x + width / 2, ndcgs, width=width, label="NDCG@12")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Overall Reranking Metrics ({split})")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Right panel: MAP@12 across user activity buckets (cold -> heavy buyers).
    bx = np.arange(len(ACTIVITY_BUCKETS))
    for run in runs:
        act = run.get("slices", {}).get("activity_bucket", {})
        vals = [float(act.get(b, {}).get("map@12") or 0.0) for b in ACTIVITY_BUCKETS]
        axes[1].plot(bx, vals, marker="o", label=run["run_name"])

    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(list(ACTIVITY_BUCKETS))
    axes[1].set_xlabel("Prior purchases (activity_bucket)")
    axes[1].set_ylabel("MAP@12")
    axes[1].set_title(f"MAP@12 by User Activity ({split})")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _compute_cross_family_overlaps(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare top-12 overlap between LightGBM and Neural runs when Parquet files exist."""
    lgbm_runs = [r for r in runs if r.get("model_family") == "lightgbm"]
    neural_runs = [r for r in runs if r.get("model_family") == "neural"]
    overlaps: list[dict[str, Any]] = []

    for lgb_run in lgbm_runs:
        lgb_path = Path(lgb_run.get("predictions_path", ""))
        if not lgb_path.is_file():
            continue
        lgb_df = pl.read_parquet(lgb_path)

        for nn_run in neural_runs:
            nn_path = Path(nn_run.get("predictions_path", ""))
            if not nn_path.is_file():
                continue
            nn_df = pl.read_parquet(nn_path)
            stats = top_k_overlap(lgb_df, nn_df, k=12)
            overlaps.append({
                "model_a": lgb_run["run_name"],
                "model_b": nn_run["run_name"],
                **stats,
            })

    return overlaps


def compare_runs(
    variant: str | None = None,
    split: str = "val",
    ranking_cfg: dict[str, Any] | None = None,
    report_root: Path | None = None,
) -> dict[str, Any]:
    """Aggregate tracked ranking runs into Markdown, LaTeX, JSON, and PNG comparison artifacts."""
    cfg = ranking_cfg or load_config()
    v = variant or default_variant()
    paths = RankingPaths(cfg, v)

    runs_dir = paths.runs / split
    runs = load_run_logs(runs_dir)
    if not runs:
        raise FileNotFoundError(
            f"no ranking run logs found in {runs_dir}; train at least one model first"
        )

    overlaps = _compute_cross_family_overlaps(runs)

    out_root = report_root if report_root is not None else ROOT / "report"
    suffix = "_dev" if v == "dev" else ""
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    md_path = tables_dir / f"ranking_comparison{suffix}.md"
    tex_path = tables_dir / f"ranking_comparison{suffix}.tex"
    fig_path = figures_dir / f"ranking_comparison{suffix}.png"

    md_text = format_markdown_report(runs, split=split, overlaps=overlaps)
    tex_text = format_latex_table(runs, split=split)

    md_path.write_text(md_text)
    tex_path.write_text(tex_text)
    plot_comparison(runs, split=split, out_path=fig_path)

    summary = {
        "variant": v,
        "split": split,
        "n_runs": len(runs),
        "best_run": runs[0]["run_name"],
        "best_map@12": runs[0]["metrics"].get("map@12"),
        "overlaps": overlaps,
        "artifacts": {
            "markdown": str(md_path),
            "latex": str(tex_path),
            "figure": str(fig_path),
        },
    }
    summary_path = runs_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.ranking.compare",
        description="Compare LightGBM and Neural reranker runs and generate report tables/plots.",
        allow_abbrev=False,
    )
    parser.add_argument("--variant", choices=VARIANTS, default=None, help="dev or full (default: RECSYS_DATA)")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="split to compare (default: val)")
    parser.add_argument("--config", type=Path, default=None, help="optional path to ranking.yaml")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    summary = compare_runs(variant=args.variant, split=args.split, ranking_cfg=cfg)
    print(f"Compared {summary['n_runs']} run(s) on {summary['variant']}/{summary['split']}.")
    print(f"Best run: {summary['best_run']} (MAP@12 = {summary['best_map@12']:.5f})")
    print(f"Tables:  {summary['artifacts']['markdown']}")
    print(f"Figure:  {summary['artifacts']['figure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
