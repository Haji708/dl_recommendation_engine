"""Two-stage reranking module (Neural reranker and LightGBM comparison)."""
from .blend import (
    BLEND_METHODS,
    DEFAULT_TUNE_WEIGHTS,
    blend_predictions,
    run_blend,
    tune_blend_weight,
)
from .candidates import generate_fallback_candidates
from .compare import (
    compare_runs,
    evaluate_predictions,
    evaluate_user_slices,
    load_run_logs,
    predictions_frame_to_dict,
    top_k_overlap,
)
from .config import DEFAULT_CONFIG, RankingPaths, load_config
from .features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_SETS,
    GROUP_COL,
    ID_COLS,
    INTERACTION_NUM_COLS,
    ITEM_CAT_COLS,
    ITEM_NUM_COLS,
    LABEL_COL,
    NUMERICAL_COLS,
    RETRIEVAL_NUM_COLS,
    USER_CAT_COLS,
    USER_NUM_COLS,
    attach_labels,
    build_ranking_frame,
    categorical_cardinalities,
    get_feature_columns,
    prepare_training_frame,
    query_group_sizes,
)
from .io import (
    CANDIDATE_REQUIRED_COLS,
    PAD,
    PREDICTION_COLS,
    check_reranker_splits,
    export_predictions,
    load_candidates,
    normalize_candidates,
    rank_predictions,
)
from .lgbm_ranker import DEFAULT_LGBM_PARAMS, SUPPORTED_OBJECTIVES, LightGBMReranker
from .neural_dataset import (
    NumericalScaler,
    PreparedNeuralData,
    UserSequenceTable,
    iter_group_batches,
    iter_row_batches,
    prepare_neural_data,
)
from .train import run_inference, run_training

# Lazily loaded so importing src.ranking does not load PyTorch in LightGBM-only runs.
_NEURAL_EXPORTS = (
    "DEFAULT_NEURAL_PARAMS",
    "SUPPORTED_LOSSES",
    "TargetAttention",
    "CrossNetV2",
    "DINDCNNet",
    "NeuralReranker",
    "compute_listnet_loss",
    "compute_bce_loss",
    "mean_ap_at_k",
)

__all__ = [
    "DEFAULT_CONFIG",
    "RankingPaths",
    "load_config",
    "PAD",
    "CANDIDATE_REQUIRED_COLS",
    "PREDICTION_COLS",
    "check_reranker_splits",
    "load_candidates",
    "normalize_candidates",
    "rank_predictions",
    "export_predictions",
    "generate_fallback_candidates",
    "ID_COLS",
    "GROUP_COL",
    "LABEL_COL",
    "ITEM_CAT_COLS",
    "USER_CAT_COLS",
    "CATEGORICAL_COLS",
    "RETRIEVAL_NUM_COLS",
    "USER_NUM_COLS",
    "ITEM_NUM_COLS",
    "INTERACTION_NUM_COLS",
    "NUMERICAL_COLS",
    "FEATURE_COLS",
    "FEATURE_SETS",
    "get_feature_columns",
    "categorical_cardinalities",
    "build_ranking_frame",
    "attach_labels",
    "prepare_training_frame",
    "query_group_sizes",
    "DEFAULT_LGBM_PARAMS",
    "SUPPORTED_OBJECTIVES",
    "LightGBMReranker",
    "NumericalScaler",
    "UserSequenceTable",
    "PreparedNeuralData",
    "prepare_neural_data",
    "iter_row_batches",
    "iter_group_batches",
    "evaluate_predictions",
    "evaluate_user_slices",
    "predictions_frame_to_dict",
    "top_k_overlap",
    "load_run_logs",
    "compare_runs",
    "BLEND_METHODS",
    "DEFAULT_TUNE_WEIGHTS",
    "blend_predictions",
    "tune_blend_weight",
    "run_blend",
    "run_training",
    "run_inference",
    *_NEURAL_EXPORTS,
]


def __getattr__(name: str):
    if name in _NEURAL_EXPORTS:
        from . import neural_ranker

        return getattr(neural_ranker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
