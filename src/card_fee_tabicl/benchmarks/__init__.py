"""TabICLv2 vs LightGBM multi-scale, real-data, and CPU profiling benchmarks."""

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
from .real_eval import evaluate_real_regime, train_label_and_order

__all__ = [
    "CREDIT_DEFAULT_CATEGORICAL_COLS",
    "CREDIT_DEFAULT_EXPOSURE_COL",
    "CREDIT_DEFAULT_FEATURE_COLS",
    "CREDIT_DEFAULT_TARGET_COL",
    "CpuBenchCase",
    "DEFAULT_CPU_CASES",
    "DEFAULT_CREDIT_TRAIN_SIZES",
    "DEFAULT_REAL_BANK_TRAIN_SIZES",
    "DEFAULT_SCALE_SPECS",
    "REAL_BANK_CATEGORICAL_COLS",
    "REAL_BANK_FEATURE_COLS",
    "REAL_BANK_TARGET_COL",
    "ScaleSpec",
    "download_taiwan_credit_default",
    "download_uci_bank_marketing",
    "evaluate_real_regime",
    "format_cpu_benchmark_report",
    "format_credit_default_report",
    "format_real_bank_report",
    "format_scale_comparison_report",
    "generate_sample_datasets",
    "load_taiwan_credit_default",
    "load_uci_bank_marketing",
    "run_cpu_benchmark",
    "run_credit_default_benchmark",
    "run_oot_experiment",
    "run_real_bank_benchmark",
    "run_scale_comparison",
    "train_label_and_order",
]
