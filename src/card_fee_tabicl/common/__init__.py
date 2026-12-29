"""Shared model-agnostic utilities (I/O, schema, evaluation, runtime, data, ranking metrics)."""

from .data import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    METADATA_AND_TARGET_COLS,
    filter_eligible_pool,
    generate_card_fee_dataset,
    load_card_fee_dataset,
)
from .evaluation import (
    build_predictions_frame,
    evaluate_classification,
    map_labels_to_indices,
    maybe_evaluate_predictions,
    resolve_positive_class,
    to_python_scalar,
)
from .metrics import (
    compare_predictions,
    compute_decile_table,
    decile_metrics_from_counts,
    evaluate_ranking,
    format_report,
)
from .runtime import (
    configure_cpu_threads,
    detect_container_cpus,
    predict_proba_chunked,
    resolve_kv_cache_mode,
    stratified_subsample,
)
from .tabular_io import (
    TabularSchema,
    infer_schema,
    metadata_path_for,
    prepare_features,
    read_tabular,
    write_tabular,
)

__all__ = [
    "CATEGORICAL_COLS",
    "FEATURE_COLS",
    "METADATA_AND_TARGET_COLS",
    "TabularSchema",
    "build_predictions_frame",
    "compare_predictions",
    "compute_decile_table",
    "configure_cpu_threads",
    "decile_metrics_from_counts",
    "detect_container_cpus",
    "evaluate_classification",
    "evaluate_ranking",
    "filter_eligible_pool",
    "format_report",
    "generate_card_fee_dataset",
    "infer_schema",
    "load_card_fee_dataset",
    "map_labels_to_indices",
    "maybe_evaluate_predictions",
    "metadata_path_for",
    "predict_proba_chunked",
    "prepare_features",
    "read_tabular",
    "resolve_kv_cache_mode",
    "resolve_positive_class",
    "stratified_subsample",
    "to_python_scalar",
    "write_tabular",
]
