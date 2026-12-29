"""Pure TabICLv2 subpackage (zero LightGBM imports)."""

from .model_store import TABICL_V2_CHECKPOINT, resolve_tabicl_model_path
from .runner import fit_predict_tabicl, load_predict_tabicl
from .service import (
    TabICLModelMetadata,
    TabICLTrainConfig,
    evaluate_classification,
    load_tabicl_bundle,
    metadata_path_for,
    predict_proba_matrix_chunked,
    predict_tabicl,
    save_tabicl_bundle,
    train_tabicl,
)

__all__ = [
    "TABICL_V2_CHECKPOINT",
    "TabICLModelMetadata",
    "TabICLTrainConfig",
    "evaluate_classification",
    "fit_predict_tabicl",
    "load_predict_tabicl",
    "load_tabicl_bundle",
    "metadata_path_for",
    "predict_proba_matrix_chunked",
    "predict_tabicl",
    "resolve_tabicl_model_path",
    "save_tabicl_bundle",
    "train_tabicl",
]
