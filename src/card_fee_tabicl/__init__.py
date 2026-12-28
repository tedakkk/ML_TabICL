"""Card annual fee pay-and-retain sample project powered by TabICLv2."""

from .benchmark import (
    DEFAULT_SCALE_SPECS,
    ScaleSpec,
    format_scale_comparison_report,
    generate_sample_datasets,
    run_scale_comparison,
)
from .cpu_benchmark import (
    DEFAULT_CPU_CASES,
    CpuBenchCase,
    format_cpu_benchmark_report,
    run_cpu_benchmark,
)
from .credit_default import (
    CREDIT_DEFAULT_CATEGORICAL_COLS,
    CREDIT_DEFAULT_EXPOSURE_COL,
    CREDIT_DEFAULT_FEATURE_COLS,
    CREDIT_DEFAULT_TARGET_COL,
    DEFAULT_CREDIT_TRAIN_SIZES,
    download_taiwan_credit_default,
    format_credit_default_report,
    load_taiwan_credit_default,
    run_credit_default_benchmark,
)
from .data import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    filter_eligible_pool,
    generate_card_fee_dataset,
    load_card_fee_dataset,
)
from .metrics import (
    compare_predictions,
    compute_decile_table,
    decile_metrics_from_counts,
    evaluate_ranking,
    format_report,
)
from .model_store import TABICL_V2_CHECKPOINT, resolve_tabicl_model_path
from .pipeline import run_oot_experiment
from .real_bank import (
    DEFAULT_REAL_BANK_TRAIN_SIZES,
    REAL_BANK_CATEGORICAL_COLS,
    REAL_BANK_FEATURE_COLS,
    REAL_BANK_TARGET_COL,
    download_uci_bank_marketing,
    format_real_bank_report,
    load_uci_bank_marketing,
    run_real_bank_benchmark,
)
from .runtime import (
    configure_cpu_threads,
    detect_container_cpus,
    predict_proba_chunked,
    resolve_kv_cache_mode,
    stratified_subsample,
)

__all__ = [
    "CATEGORICAL_COLS",
    "CREDIT_DEFAULT_CATEGORICAL_COLS",
    "CREDIT_DEFAULT_EXPOSURE_COL",
    "CREDIT_DEFAULT_FEATURE_COLS",
    "CREDIT_DEFAULT_TARGET_COL",
    "CpuBenchCase",
    "DEFAULT_CPU_CASES",
    "DEFAULT_CREDIT_TRAIN_SIZES",
    "DEFAULT_REAL_BANK_TRAIN_SIZES",
    "DEFAULT_SCALE_SPECS",
    "FEATURE_COLS",
    "REAL_BANK_CATEGORICAL_COLS",
    "REAL_BANK_FEATURE_COLS",
    "REAL_BANK_TARGET_COL",
    "ScaleSpec",
    "TABICL_V2_CHECKPOINT",
    "compare_predictions",
    "compute_decile_table",
    "configure_cpu_threads",
    "decile_metrics_from_counts",
    "detect_container_cpus",
    "download_taiwan_credit_default",
    "download_uci_bank_marketing",
    "evaluate_ranking",
    "filter_eligible_pool",
    "format_cpu_benchmark_report",
    "format_credit_default_report",
    "format_report",
    "format_real_bank_report",
    "format_scale_comparison_report",
    "generate_card_fee_dataset",
    "generate_sample_datasets",
    "load_card_fee_dataset",
    "load_taiwan_credit_default",
    "load_uci_bank_marketing",
    "predict_proba_chunked",
    "resolve_kv_cache_mode",
    "resolve_tabicl_model_path",
    "run_cpu_benchmark",
    "run_credit_default_benchmark",
    "run_oot_experiment",
    "run_real_bank_benchmark",
    "run_scale_comparison",
    "stratified_subsample",
]
