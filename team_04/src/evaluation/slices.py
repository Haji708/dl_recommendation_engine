"""Cold-start and per-group results, each with its exact group size.

    user_slices(preds, api.load_targets("val"))       # per group of users
    item_slices(preds, api.load_target_pairs("val"))  # per group of (user, article) pairs

`preds` is {customer_idx: [article_idx, ...]}, best first. Both return plain
dicts that can be written to JSON.
"""
from __future__ import annotations

from collections.abc import Sequence

from .metrics import PAD, Predictions, map_at_k, ndcg_at_k, recall_at_k, top_k
from .tables import column

ACTIVITY_BUCKETS = ("0", "1-4", "5-19", "20+")
USER_FLAGS = ("is_cold_user", "is_cold_user_window")
ITEM_FLAGS = ("is_cold_item", "is_cold_item_window")


def user_slices(
    predictions: Predictions, targets, k: int = 12, extra_recall_ks: Sequence[int] = ()
) -> dict[str, dict[str, dict]]:
    """MAP, NDCG and Recall@k per user group; `targets` is shaped like load_targets(split).

    Result: {slice: {group: {"n": users, "n_pairs": relevant pairs, "map@12": ..}}}.
    An empty group has n = 0 and None for every metric. Pass
    extra_recall_ks=(100,) for retrieval runs.
    """
    users = column(targets, "customer_idx")
    truth = {u: set(items) - {PAD} for u, items in zip(users, column(targets, "articles"))}
    recall_ks = (k, *extra_recall_ks)

    def report(group: list[int]) -> dict:
        sub = {u: truth[u] for u in group if truth[u]}
        out = {"n": len(sub), "n_pairs": sum(map(len, sub.values()))}
        out[f"map@{k}"] = map_at_k(predictions, sub, k) if sub else None
        out[f"ndcg@{k}"] = ndcg_at_k(predictions, sub, k) if sub else None
        for r in recall_ks:
            out[f"recall@{r}"] = recall_at_k(predictions, sub, r) if sub else None
        return out

    def split_by(name: str, keys: Sequence[str], values: list[str]) -> dict:
        unknown = set(values) - set(keys)
        if unknown:  # never drop users silently
            raise ValueError(f"unknown {name} values: {sorted(unknown)}")
        return {key: report([u for u, v in zip(users, values) if v == key]) for key in keys}

    result = {
        "activity_bucket": split_by("activity_bucket", ACTIVITY_BUCKETS, column(targets, "activity_bucket"))
    }
    for flag in USER_FLAGS:
        values = [str(bool(v)).lower() for v in column(targets, flag)]
        result[flag] = split_by(flag, ("true", "false"), values)
    return result


def item_slices(predictions: Predictions, pairs, ks: Sequence[int] = (12,)) -> dict[str, dict[str, dict]]:
    """Pair-level recall (hits / pairs) for cold and warm articles.

    `pairs` is shaped like load_target_pairs(split). The flag belongs to the
    article, so one user can count in both groups.
    Result: {flag: {"true"/"false": {"n": pairs, "hits@12": .., "recall@12": ..}}}.
    """
    users = column(pairs, "customer_idx")
    articles = column(pairs, "article_idx")
    tops = {k: {u: set(top_k(predictions.get(u, ()), k)) for u in set(users)} for k in ks}

    result = {}
    for flag in ITEM_FLAGS:
        flags = column(pairs, flag)
        result[flag] = {}
        for value in (True, False):
            group = [(u, a) for u, a, f in zip(users, articles, flags) if bool(f) is value and a != PAD]
            entry: dict = {"n": len(group)}
            for k in ks:
                hits = sum(a in tops[k][u] for u, a in group)
                entry[f"hits@{k}"] = hits
                entry[f"recall@{k}"] = hits / len(group) if group else None
            result[flag][str(value).lower()] = entry
    return result
