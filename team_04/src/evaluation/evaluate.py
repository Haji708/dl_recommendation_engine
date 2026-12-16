"""Score a baseline or a prediction file and record the run.

    python -m src.evaluation.evaluate --baseline popularity_1w
    python -m src.evaluation.evaluate --stage retrieval --model two_tower --preds cands.parquet

Prediction files have one row per (user, article): customer_idx, article_idx,
rank (1 = best), optionally score (ignored: rank decides the order).

Writes runs/eval/<variant>/<split>/<model>.json. The test split is refused
unless --confirm-test is given. polars and src.data are only imported once
real data or a Parquet file has to be read.
"""
from __future__ import annotations

import argparse
import json
import numbers
import os
import random
import re
import sys
import warnings
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from .baselines import PopularityBaseline, RecentPurchaseBaseline
from .metrics import PAD, map_at_k, ndcg_at_k, recall_at_k
from .slices import item_slices, user_slices
from .tables import column, has_column

ROOT = Path(__file__).resolve().parents[2]  # team_04/
VARIANTS = ("dev", "full")
BASELINES = ("popularity_1w", "popularity_26w", "recent")
PRED_COLUMNS = ("customer_idx", "article_idx", "rank")
TOP = 12  # cutoff of the headline metrics and length of the baseline lists
BUCKETS = 16  # user buckets for converting a polars prediction table
DEFAULT_KS = {"rerank": [TOP], "retrieval": [100, 500]}


def _check_row(user: int, article: int, rank: int) -> None:
    if user < 0 or article < 0:
        raise ValueError(f"negative id: customer_idx={user}, article_idx={article}")
    if rank < 1:
        raise ValueError(f"rank is 1-based, got {rank} for customer_idx={user}")


def _integer_error(name: str) -> ValueError:
    return ValueError(f"predictions column {name!r} must hold integers without nulls")


def _rank_rows(table, users: list[int]) -> tuple[dict[int, list[int]], int, int]:
    """(predictions, padding rows, repeated rows) from column dicts or row dicts."""
    columns = [column(table, name) for name in PRED_COLUMNS]
    for name, values in zip(PRED_COLUMNS, columns):
        if any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in values):
            raise _integer_error(name)

    best: dict[tuple[int, int], int] = {}
    padding = repeated = 0
    for user, article, rank in zip(*columns):
        _check_row(user, article, rank)
        if user == PAD or article == PAD:
            padding += 1
            continue
        if (user, article) in best:
            repeated += 1
        best[user, article] = min(rank, best.get((user, article), rank))

    ranked: dict[int, dict[int, int]] = {}  # user -> {rank: article}
    for (user, article), rank in best.items():
        if ranked.setdefault(user, {}).setdefault(rank, article) != article:
            raise ValueError(f"customer_idx={user} has two articles with rank {rank}")

    predictions = {}
    for user in users:
        by_rank = ranked.get(user, {})
        predictions[user] = [by_rank[rank] for rank in sorted(by_rank)]
    return predictions, padding, repeated


def _rank_frame(table, users: list[int]) -> tuple[dict[int, list[int]], int, int]:
    """The same as _rank_rows for a polars DataFrame, one bucket of users at a time.

    Retrieval files have tens of millions of rows: the buckets keep the peak memory low.
    """
    import polars as pl

    table = table.select(PRED_COLUMNS)
    for name, dtype in table.schema.items():
        if table.height and (not dtype.is_integer() or table[name].null_count()):
            raise _integer_error(name)

    predictions: dict[int, list[int]] = {user: [] for user in users}
    if not table.height:
        return predictions, 0, 0
    user, article, rank = (pl.col(name) for name in PRED_COLUMNS)
    broken = table.filter((user < 0) | (article < 0) | (rank < 1))
    if broken.height:
        _check_row(*broken.row(0))

    padding = repeated = 0
    ties: list[tuple[int, int]] = []  # (customer_idx, rank) used by two articles
    for bucket in range(BUCKETS):
        part = table.filter(user % BUCKETS == bucket)
        rows_before = part.height
        part = part.filter((user != PAD) & (article != PAD))
        padding += rows_before - part.height
        best = part.group_by("customer_idx", "article_idx").agg(rank.min())
        repeated += part.height - best.height
        tied = best.group_by("customer_idx", "rank").len().filter(pl.col("len") > 1)
        if tied.height:
            ties.append(tied.sort("customer_idx", "rank").select("customer_idx", "rank").row(0))
            continue
        lists = best.sort("customer_idx", "rank").group_by("customer_idx", maintain_order=True).agg(article)
        for owner, articles in zip(lists["customer_idx"].to_list(), lists["article_idx"].to_list()):
            if owner in predictions:
                predictions[owner] = articles

    if ties:
        owner, tied_rank = min(ties)
        raise ValueError(f"customer_idx={owner} has two articles with rank {tied_rank}")
    return predictions, padding, repeated


def to_predictions(table, users: Iterable[int]) -> dict[int, list[int]]:
    """{user: [article_idx, ...] by rank} for exactly the given users.

    Raises ValueError on a broken table. Warns about padding rows, repeated
    (customer_idx, article_idx) pairs (the best rank is kept) and users without
    predictions (they keep an empty list). Rows of other users are ignored.
    """
    missing = [name for name in PRED_COLUMNS if not has_column(table, name)]
    if missing:
        raise ValueError(f"predictions lack the column(s) {missing}")
    is_frame = hasattr(table, "lazy")  # a polars DataFrame
    predictions, padding, repeated = (_rank_frame if is_frame else _rank_rows)(table, list(users))
    without = sum(not articles for articles in predictions.values())

    if padding:
        warnings.warn(f"dropped {padding} row(s) with id {PAD}", stacklevel=2)
    if repeated:
        warnings.warn(f"dropped {repeated} repeated (customer_idx, article_idx) row(s)", stacklevel=2)
    if without:
        warnings.warn(
            f"{without} of {len(predictions)} target users have no predictions; they score 0", stacklevel=2
        )
    return predictions


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.evaluation.evaluate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,  # "--con" must not stand in for --confirm-test
    )
    ap.add_argument("--variant", choices=VARIANTS, help="data to use (default: RECSYS_DATA, else dev)")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="default: val")
    ap.add_argument("--confirm-test", action="store_true", help="required for --split test")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", choices=BASELINES)
    source.add_argument("--preds-path", "--preds", type=Path, help="prediction Parquet file")
    ap.add_argument(
        "--model-name", "--model", help="name of the run; required with --preds-path, else the baseline's"
    )
    ap.add_argument("--pop-weeks", type=int, help="popularity over the last N weeks (baselines only)")
    ap.add_argument("--stage", choices=list(DEFAULT_KS), default="rerank", help="default: rerank")
    ap.add_argument(
        "--k", type=int, nargs="+", help="extra Recall@K cutoffs (default: 12; retrieval: 100 500)"
    )
    ap.add_argument("--seed", type=int, default=42)
    return ap


def _check_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fill in the defaults and refuse bad combinations. Reads no data."""
    if args.split == "test" and not args.confirm_test:
        ap.error("REFUSED: the test split is touched once, for the final numbers. "
                 "Pass --confirm-test if this is that run.")

    env = os.environ.get("RECSYS_DATA")
    if env is not None and env not in VARIANTS:
        ap.error(f"RECSYS_DATA must be one of {VARIANTS} or unset, got {env!r}")
    args.variant = args.variant or env or "dev"

    args.k = sorted(set(args.k or DEFAULT_KS[args.stage]))
    if args.k[0] < 1:
        ap.error("--k values must be >= 1")

    if args.baseline:
        if args.stage == "retrieval" or args.k[-1] > TOP:
            ap.error(f"baselines return top-{TOP} lists: use --stage rerank and k <= {TOP}")
        if args.pop_weeks is not None:
            if args.pop_weeks < 1:
                ap.error("--pop-weeks must be >= 1")
            if args.baseline == "popularity_26w":
                ap.error("--pop-weeks cannot be combined with popularity_26w")
        if not args.model_name:
            args.model_name = args.baseline
            if args.pop_weeks is not None:
                prefix = "recent" if args.baseline == "recent" else "popularity"
                args.model_name = f"{prefix}_last{args.pop_weeks}w"
    else:
        if args.pop_weeks is not None:
            ap.error("--pop-weeks is only for baselines")
        if not args.model_name:
            ap.error("--model-name is required with --preds-path")

    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.model_name):
        ap.error("--model-name may only hold letters, digits, '.', '_' and '-'")


def _seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def _read_parquet(path: Path):
    import polars as pl

    return pl.read_parquet(path)


def _baseline_predictions(args: argparse.Namespace, users: list[int], data) -> dict[int, list[int]]:
    mode = "26w" if args.baseline == "popularity_26w" else "1w"
    popularity = PopularityBaseline(mode, n_weeks=args.pop_weeks).fit_split(args.split, data, args.variant)
    if args.baseline != "recent":
        return popularity.predict(users, TOP)
    sequences = data.load_user_sequences(args.split, args.variant)
    return RecentPurchaseBaseline(popularity).predict(users, sequences, TOP)


def main(argv: list[str] | None = None, *, data=None, read_table=None, runs_dir: Path | None = None) -> Path:
    """Run one evaluation and return the path of its JSON log.

    `data` (default src.data.api), `read_table` (default polars Parquet) and
    `runs_dir` (default runs/eval) can be replaced, e.g. in tests.
    """
    ap = _parser()
    args = ap.parse_args(argv)
    _check_args(ap, args)  # the test lock: nothing has been read yet
    _seed(args.seed)

    if data is None:
        from src.data import api as data

    targets = data.load_targets(args.split, args.variant)
    users = column(targets, "customer_idx")
    truth = dict(zip(users, column(targets, "articles")))

    notes = []
    if args.baseline:
        notes.append(f"baseline: {args.baseline}")
        if args.pop_weeks is not None:
            notes.append(f"pop_weeks: {args.pop_weeks}")
        predictions = _baseline_predictions(args, users, data)
    else:
        notes.append(f"predictions: {args.preds_path.name}")
        table = (read_table or _read_parquet)(args.preds_path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                predictions = to_predictions(table, users)
            except ValueError as error:
                ap.error(str(error))
        for warning in caught:
            print(f"warning: {warning.message}", file=sys.stderr)
            notes.append(f"warning: {warning.message}")

    overall = {
        f"map@{TOP}": map_at_k(predictions, truth, TOP),
        f"ndcg@{TOP}": ndcg_at_k(predictions, truth, TOP),
    }
    for k in sorted({TOP, *args.k}):
        overall[f"recall@{k}"] = recall_at_k(predictions, truth, k)

    pairs = data.load_target_pairs(args.split, args.variant)
    extra = [k for k in args.k if k != TOP]
    record = {
        "model_name": args.model_name,
        "stage": args.stage,
        "split": args.split,
        "data_variant": args.variant,
        "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_users": len(users),
        "n_target_pairs": len(column(pairs, "customer_idx")),
        "overall": overall,
        "slices": user_slices(predictions, targets, TOP, extra_recall_ks=extra),
        "item_slices": item_slices(predictions, pairs, ks=[TOP, *extra]),
        "notes": notes,
    }

    path = Path(runs_dir or ROOT / "runs" / "eval") / args.variant / args.split / f"{args.model_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.model_name} [{args.variant}/{args.split}] " +
          "  ".join(f"{name}={value:.5f}" for name, value in overall.items()))
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    main()
