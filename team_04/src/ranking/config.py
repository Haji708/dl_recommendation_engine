"""Ranking module config and on-disk artifact paths."""
from __future__ import annotations

from pathlib import Path

import yaml

from src.data.config import VARIANTS, default_variant

ROOT = Path(__file__).resolve().parents[2]  # team_04/
DEFAULT_CONFIG = ROOT / "configs" / "ranking.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class RankingPaths:
    """Resolved output directories for checkpoints, run logs, candidates and predictions."""

    def __init__(self, cfg: dict, variant: str | None = None):
        v = variant or default_variant()
        if v not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {v!r}")
        self.variant = v
        paths = cfg["paths"]
        suffix = "dev" if v == "dev" else "full"
        self.checkpoints = _resolve(paths["checkpoints"]) / v
        self.runs = _resolve(paths[f"runs_{suffix}"])
        self.candidates = _resolve(paths[f"candidates_{suffix}"])
        self.predictions = _resolve(paths[f"predictions_{suffix}"])

    def candidate_file(self, split: str, source: str = "fallback") -> Path:
        return self.candidates / f"{source}_{split}.parquet"

    def prediction_file(self, split: str, model: str) -> Path:
        return self.predictions / f"{model}_{split}.parquet"

    def checkpoint_dir(self, model: str, train_split: str) -> Path:
        return self.checkpoints / f"{model}_{train_split}"

    def run_file(self, split: str, model: str) -> Path:
        return self.runs / split / f"{model}.json"
