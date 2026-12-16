"""Leak-free baselines: global popularity and recent purchases.

    pop    = PopularityBaseline().fit_split("val")            # last 7 days
    recent = RecentPurchaseBaseline(pop).predict_split("val")  # {customer_idx: [article_idx, ...]}

Both only see data with t_dat < cutoff: item features, history and sequences of
the split. load_targets(split) is used for the list of users and nothing else.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import date, timedelta

from .metrics import PAD
from .tables import column, has_column

# mode -> item-feature column
MODES = {"1w": "sales_1w", "26w": "sales_hist"}


def _data_api():
    from src.data import api  # imported late: it needs polars

    return api


class PopularityBaseline:
    """The same best-selling articles for every user.

    Order: sales descending, then article_idx ascending. Articles without a sale
    in the window are never recommended. `n_weeks`, if given, overrides `mode`
    and counts sales from the history.
    """

    def __init__(self, mode: str = "1w", n_weeks: int | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
        if n_weeks is not None and n_weeks < 1:
            raise ValueError(f"n_weeks must be >= 1, got {n_weeks}")
        self.mode = mode
        self.n_weeks = n_weeks
        self.ranked: list[int] | None = None

    def fit(self, items=None, history=None, cutoff: date | None = None) -> PopularityBaseline:
        """Rank articles from `items` (item features) or from `history` + `cutoff`.

        Item features are used when `n_weeks` is None and they hold the column of
        `mode`. Mode "1w" otherwise falls back to the last 7 days of history.
        """
        name = MODES[self.mode]
        if self.n_weeks is None and items is not None and has_column(items, name):
            sales = dict(zip(column(items, "article_idx"), column(items, name)))
        else:
            if self.n_weeks is None and self.mode != "1w":
                raise ValueError(f"mode {self.mode!r} needs item features with column {name!r}")
            if history is None or cutoff is None:
                raise ValueError("ranking from history needs both `history` and `cutoff`")
            start = cutoff - timedelta(weeks=self.n_weeks or 1)
            sales = Counter(
                article
                for day, article in zip(column(history, "t_dat"), column(history, "article_idx"))
                if start <= day < cutoff
            )
        sold = [(article, n) for article, n in sales.items() if article != PAD and n > 0]
        self.ranked = [article for article, _ in sorted(sold, key=lambda s: (-s[1], s[0]))]
        return self

    def fit_split(self, split: str, data=None, variant: str | None = None) -> PopularityBaseline:
        """Fit from the data loaders (`data` defaults to src.data.api)."""
        data = data or _data_api()
        items = None
        if self.n_weeks is None:
            items = data.load_item_features(split, variant)
            if has_column(items, MODES[self.mode]):
                return self.fit(items=items)
        # history_weeks is passed so that n_weeks > 26 is not cut to the loader's default
        history = data.load_history(split, variant, history_weeks=self.n_weeks or 1)
        return self.fit(items=items, history=history, cutoff=data.get_cutoff(split))

    def top(self, n: int = 12) -> list[int]:
        if self.ranked is None:
            raise RuntimeError("call fit() or fit_split() first")
        return self.ranked[:n]

    def predict(self, users: Iterable[int], n: int = 12) -> dict[int, list[int]]:
        top = self.top(n)
        return {user: list(top) for user in users}


def recent_items(seq: Iterable[int] | None, n: int = 12) -> list[int]:
    """Up to `n` distinct non-padding articles, most recent first (`seq` has it last)."""
    out: list[int] = []
    for article in reversed(list(seq or ())):
        if len(out) == n:
            break
        if article != PAD and article not in out:
            out.append(article)
    return out


class RecentPurchaseBaseline:
    """A user's latest distinct purchases, filled up with popular articles."""

    def __init__(self, popularity: PopularityBaseline | None = None):
        self.popularity = popularity or PopularityBaseline()

    def predict(self, users: Iterable[int], sequences, n: int = 12) -> dict[int, list[int]]:
        """`sequences` is shaped like load_user_sequences(split): customer_idx, seq.

        Users without a row get the popularity list.
        """
        if self.popularity.ranked is None:
            raise RuntimeError("fit the popularity baseline first")
        users = list(users)
        if hasattr(sequences, "lazy"):  # polars: convert only the wanted users' sequences
            import polars as pl

            dtype = sequences.schema["customer_idx"]
            wanted = pl.DataFrame({"customer_idx": users}, schema={"customer_idx": dtype})
            sequences = sequences.join(wanted, on="customer_idx", how="semi")
        seqs = dict(zip(column(sequences, "customer_idx"), column(sequences, "seq")))
        out = {}
        for user in users:
            picks = recent_items(seqs.get(user), n)
            own = set(picks)
            for article in self.popularity.ranked:
                if len(picks) >= n:
                    break
                if article not in own:
                    picks.append(article)
            out[user] = picks
        return out

    def predict_split(
        self, split: str, data=None, variant: str | None = None, n: int = 12
    ) -> dict[int, list[int]]:
        """Predictions for every user of the split. Fits the popularity baseline if needed."""
        data = data or _data_api()
        if self.popularity.ranked is None:
            self.popularity.fit_split(split, data, variant)
        users = column(data.load_targets(split, variant), "customer_idx")
        return self.predict(users, data.load_user_sequences(split, variant), n)
