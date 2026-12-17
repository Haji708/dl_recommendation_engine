"""LightGBM Stage-2 reranker supporting LambdaRank (primary) and Binary Logloss (ablation).

Consumes feature DataFrames built by `src.ranking.features.build_ranking_frame`,
scores candidate (customer_idx, article_idx) pairs, and exports top-12 predictions
in the exact Evaluation Parquet contract.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .features import CATEGORICAL_COLS, FEATURE_COLS, LABEL_COL, query_group_sizes
from .io import rank_predictions

SUPPORTED_OBJECTIVES = ("lambdarank", "binary")

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [12],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_estimators": 1000,
    "early_stopping_rounds": 50,
}


def _import_lightgbm():
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "lightgbm is required for LightGBMReranker; install it with "
            "`python -m pip install lightgbm`"
        ) from exc
    return lgb


def _extract_feature_matrix(frame: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    """Convert selected feature columns to a contiguous float32 NumPy array."""
    missing = [col for col in feature_cols if col not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing required feature columns: {missing}")

    matrix = frame.select(list(feature_cols)).to_numpy()
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _resolve_booster_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    """Translate high-level config keys into LightGBM booster training parameters."""
    objective = str(params["objective"])
    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(
            f"unsupported LightGBM objective {objective!r}; choose from {SUPPORTED_OBJECTIVES}"
        )

    booster_params: dict[str, Any] = {
        "objective": objective,
        "learning_rate": float(params["learning_rate"]),
        "num_leaves": int(params["num_leaves"]),
        "min_child_samples": int(params["min_child_samples"]),
        "subsample": float(params["subsample"]),
        "subsample_freq": int(params["subsample_freq"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
        "seed": int(seed),
        "feature_fraction_seed": int(seed),
        "bagging_seed": int(seed),
        "data_random_seed": int(seed),
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }

    if objective == "lambdarank":
        booster_params["metric"] = str(params.get("metric", "ndcg"))
        booster_params["eval_at"] = [int(k) for k in params.get("eval_at", [12])]
    else:
        metric = str(params.get("metric", "binary_logloss"))
        # If config still has default lambdarank metric "ndcg", switch to binary_logloss.
        if metric == "ndcg":
            metric = "binary_logloss"
        booster_params["metric"] = metric

    return booster_params


def _build_lgb_dataset(
    lgb,
    frame: pl.DataFrame,
    feature_cols: Sequence[str],
    categorical_cols: Sequence[str],
    objective: str,
    reference=None,
):
    """Build a LightGBM Dataset with optional query groups for lambdarank."""
    if LABEL_COL not in frame.columns:
        raise ValueError(f"frame must contain {LABEL_COL!r}; call attach_labels() first")

    x_data = _extract_feature_matrix(frame, feature_cols)
    y_data = frame[LABEL_COL].to_numpy().astype(np.float32, copy=False)

    groups = None
    if objective == "lambdarank":
        groups = query_group_sizes(frame)

    used_cats = [col for col in categorical_cols if col in feature_cols]
    return lgb.Dataset(
        data=x_data,
        label=y_data,
        group=groups,
        feature_name=list(feature_cols),
        categorical_feature=used_cats,
        reference=reference,
        free_raw_data=True,
    )


class LightGBMReranker:
    """Wrapper around LightGBM Booster for Stage-2 candidate reranking."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        feature_cols: Sequence[str] = FEATURE_COLS,
        categorical_cols: Sequence[str] = CATEGORICAL_COLS,
        seed: int = 42,
    ):
        merged = dict(DEFAULT_LGBM_PARAMS)
        if params:
            merged.update(params)

        self.params = merged
        self.feature_cols = tuple(feature_cols)
        self.categorical_cols = tuple(categorical_cols)
        self.seed = int(seed)

        # Validate params eagerly so typos fail immediately.
        _resolve_booster_params(self.params, self.seed)

        self.booster = None
        self.best_iteration: int | None = None
        self.train_summary: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        objective: str | None = None,
        feature_cols: Sequence[str] = FEATURE_COLS,
        categorical_cols: Sequence[str] = CATEGORICAL_COLS,
    ) -> LightGBMReranker:
        """Create a reranker from the loaded configs/ranking.yaml dictionary."""
        lgbm_params = dict(cfg.get("lightgbm", {}))
        if objective is not None:
            lgbm_params["objective"] = objective
        seed = int(cfg.get("seed", 42))
        return cls(
            params=lgbm_params,
            feature_cols=feature_cols,
            categorical_cols=categorical_cols,
            seed=seed,
        )

    @property
    def objective(self) -> str:
        return str(self.params["objective"])

    def _require_fitted(self) -> None:
        if self.booster is None:
            raise RuntimeError("model is not fitted yet; call fit() or load() first")

    def fit(
        self,
        train_frame: pl.DataFrame,
        val_frame: pl.DataFrame | None = None,
        log_every: int = 0,
    ) -> dict[str, Any]:
        """Train LightGBM on `train_frame` with optional early stopping on `val_frame`."""
        if train_frame.height == 0:
            raise ValueError("train_frame is empty")

        lgb = _import_lightgbm()
        booster_params = _resolve_booster_params(self.params, self.seed)
        num_boost_round = int(self.params["n_estimators"])
        early_stopping = int(self.params.get("early_stopping_rounds", 0))

        train_ds = _build_lgb_dataset(
            lgb,
            train_frame,
            self.feature_cols,
            self.categorical_cols,
            self.objective,
        )

        valid_sets = [train_ds]
        valid_names = ["train"]
        has_val = val_frame is not None and val_frame.height > 0
        if has_val:
            val_ds = _build_lgb_dataset(
                lgb,
                val_frame,
                self.feature_cols,
                self.categorical_cols,
                self.objective,
                reference=train_ds,
            )
            valid_sets.append(val_ds)
            valid_names.append("val")

        evals_result: dict[str, dict[str, list[float]]] = {}
        callbacks = [lgb.record_evaluation(evals_result)]
        if has_val and early_stopping > 0:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping, verbose=False))
        if log_every > 0:
            callbacks.append(lgb.log_evaluation(period=log_every))

        self.booster = lgb.train(
            params=booster_params,
            train_set=train_ds,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        best_iter = int(self.booster.best_iteration)
        if best_iter <= 0:
            best_iter = int(self.booster.current_iteration())
        self.best_iteration = best_iter

        final_metrics: dict[str, dict[str, float]] = {}
        for split_name, metric_map in evals_result.items():
            final_metrics[split_name] = {}
            for metric_name, values in metric_map.items():
                if values:
                    idx = min(best_iter - 1, len(values) - 1)
                    final_metrics[split_name][metric_name] = float(values[idx])

        self.train_summary = {
            "objective": self.objective,
            "best_iteration": self.best_iteration,
            "n_train_rows": int(train_frame.height),
            "n_val_rows": int(val_frame.height) if has_val else 0,
            "n_features": len(self.feature_cols),
            "metrics": final_metrics,
        }
        return dict(self.train_summary)

    def predict_scores(
        self,
        frame: pl.DataFrame,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Predict raw ranking scores for every row in `frame`."""
        self._require_fitted()
        if frame.height == 0:
            return np.zeros(0, dtype=np.float32)
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        num_iter = self.best_iteration
        if batch_size is None or frame.height <= batch_size:
            x_data = _extract_feature_matrix(frame, self.feature_cols)
            preds = self.booster.predict(x_data, num_iteration=num_iter)
            return np.asarray(preds, dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, frame.height, batch_size):
            part = frame.slice(start, batch_size)
            x_part = _extract_feature_matrix(part, self.feature_cols)
            preds = self.booster.predict(x_part, num_iteration=num_iter)
            chunks.append(np.asarray(preds, dtype=np.float32))
        return np.concatenate(chunks)

    def score_frame(
        self,
        frame: pl.DataFrame,
        batch_size: int | None = None,
    ) -> pl.DataFrame:
        """Return DataFrame of (customer_idx, article_idx, score)."""
        scores = self.predict_scores(frame, batch_size=batch_size)
        return pl.DataFrame(
            {
                "customer_idx": frame["customer_idx"].cast(pl.Int32),
                "article_idx": frame["article_idx"].cast(pl.Int32),
                "score": pl.Series("score", scores, dtype=pl.Float32),
            }
        )

    def predict_top_k(
        self,
        frame: pl.DataFrame,
        top_k: int = 12,
        batch_size: int | None = None,
    ) -> pl.DataFrame:
        """Score candidates and rank top-K per user in the Evaluation Parquet schema."""
        scored = self.score_frame(frame, batch_size=batch_size)
        return rank_predictions(scored, top_k=top_k, score_col="score")

    def feature_importance(self, importance_type: str = "gain") -> pl.DataFrame:
        """Return feature importances sorted descending (useful for ablations & report)."""
        self._require_fitted()
        if importance_type not in ("gain", "split"):
            raise ValueError(f"importance_type must be 'gain' or 'split', got {importance_type!r}")

        values = self.booster.feature_importance(importance_type=importance_type)
        df = pl.DataFrame(
            {
                "feature": list(self.feature_cols),
                "importance": [float(v) for v in values],
            }
        )
        return df.sort(["importance", "feature"], descending=[True, False])

    def save(self, directory: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save booster (`model.txt`) and metadata (`metadata.json`) into `directory`."""
        self._require_fitted()
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        model_path = out_dir / "model.txt"
        self.booster.save_model(str(model_path), num_iteration=self.best_iteration)

        payload: dict[str, Any] = {
            "model_type": "lightgbm",
            "params": self.params,
            "feature_cols": list(self.feature_cols),
            "categorical_cols": list(self.categorical_cols),
            "seed": self.seed,
            "best_iteration": self.best_iteration,
            "train_summary": self.train_summary,
        }
        if metadata:
            payload["metadata"] = metadata

        meta_path = out_dir / "metadata.json"
        meta_path.write_text(json.dumps(payload, indent=2))
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> LightGBMReranker:
        """Load a previously saved LightGBMReranker checkpoint from `directory`."""
        lgb = _import_lightgbm()
        in_dir = Path(directory)
        meta_path = in_dir / "metadata.json"
        model_path = in_dir / "model.txt"

        payload = json.loads(meta_path.read_text())
        ranker = cls(
            params=payload["params"],
            feature_cols=payload["feature_cols"],
            categorical_cols=payload["categorical_cols"],
            seed=payload["seed"],
        )
        ranker.booster = lgb.Booster(model_file=str(model_path))
        ranker.best_iteration = payload.get("best_iteration")
        ranker.train_summary = payload.get("train_summary", {})
        return ranker
