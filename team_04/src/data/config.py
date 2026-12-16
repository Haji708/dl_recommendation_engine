"""Config loading and the on-disk layout of every data artifact."""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]  # team_04/
DEFAULT_CONFIG = ROOT / "configs" / "data.yaml"
VARIANTS = ("full", "dev")


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    # PyYAML already parses 2020-09-09 as datetime.date; accept strings too.
    for key in ("splits", "feature_cutoffs"):
        cfg[key] = {k: _as_date(v) for k, v in (cfg.get(key) or {}).items()}
    return cfg


def _as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


def default_variant() -> str:
    """`RECSYS_DATA=dev` switches every loader to the 5% dev sample."""
    v = os.environ.get("RECSYS_DATA", "full")
    if v not in VARIANTS:
        raise ValueError(f"RECSYS_DATA must be one of {VARIANTS}, got {v!r}")
    return v


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class Paths:
    def __init__(self, cfg: dict, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.raw = _resolve(cfg["paths"]["raw"])
        self.root = _resolve(cfg["paths"]["out_dev" if variant == "dev" else "out_full"])
        self.interim = self.root / "interim"
        self.processed = self.root / "processed"
        self.features = self.root / "features"

    def split_dir(self, name: str) -> Path:
        return self.processed / name

    def feature_dir(self, name: str) -> Path:
        return self.features / name


def all_cutoffs(cfg: dict) -> dict[str, date]:
    """Every named cutoff that gets features: evaluation splits + feature-only ones."""
    return {**cfg["splits"], **cfg.get("feature_cutoffs", {})}


def cutoff_of(cfg: dict, name: str) -> date:
    cutoffs = all_cutoffs(cfg)
    if name not in cutoffs:
        raise KeyError(f"unknown split {name!r}; known: {sorted(cutoffs)}")
    return cutoffs[name]


def history_start(cfg: dict, cutoff: date, history_weeks="config") -> date | None:
    weeks = cfg.get("history_weeks") if history_weeks == "config" else history_weeks
    return None if weeks is None else cutoff - timedelta(weeks=int(weeks))


def collect(lf: "pl.LazyFrame") -> "pl.DataFrame":
    """Collect with the streaming engine (low memory) when available.

    Only for order-insensitive queries: aggregations, filters, joins.
    """
    try:
        return lf.collect(engine="streaming")
    except TypeError:  # polars without the engine argument
        return lf.collect()
