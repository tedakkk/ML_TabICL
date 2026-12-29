"""Card annual fee modeling suite with isolated TabICLv2, LightGBM, and benchmark subpackages."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # common.data
    "CATEGORICAL_COLS": (".common.data", "CATEGORICAL_COLS"),
    "FEATURE_COLS": (".common.data", "FEATURE_COLS"),
    "METADATA_AND_TARGET_COLS": (".common.data", "METADATA_AND_TARGET_COLS"),
    "filter_eligible_pool": (".common.data", "filter_eligible_pool"),
    "generate_card_fee_dataset": (".common.data", "generate_card_fee_dataset"),
    "load_card_fee_dataset": (".common.data", "load_card_fee_dataset"),
    # common.evaluation
    "evaluate_classification": (".common.evaluation", "evaluate_classification"),
    # common.metrics
    "compare_predictions": (".common.metrics", "compare_predictions"),
    "compute_decile_table": (".common.metrics", "compute_decile_table"),
    "decile_metrics_from_counts": (".common.metrics", "decile_metrics_from_counts"),
    "evaluate_ranking": (".common.metrics", "evaluate_ranking"),
    "format_report": (".common.metrics", "format_report"),
    # common.runtime
    "configure_cpu_threads": (".common.runtime", "configure_cpu_threads"),
    "detect_container_cpus": (".common.runtime", "detect_container_cpus"),
    "predict_proba_chunked": (".common.runtime", "predict_proba_chunked"),
    "resolve_kv_cache_mode": (".common.runtime", "resolve_kv_cache_mode"),
    "stratified_subsample": (".common.runtime", "stratified_subsample"),
    # common.tabular_io
    "TabularSchema": (".common.tabular_io", "TabularSchema"),
    "infer_schema": (".common.tabular_io", "infer_schema"),
    "metadata_path_for": (".common.tabular_io", "metadata_path_for"),
    "prepare_features": (".common.tabular_io", "prepare_features"),
    "read_tabular": (".common.tabular_io", "read_tabular"),
    "write_tabular": (".common.tabular_io", "write_tabular"),
    # tabicl_model
    "TABICL_V2_CHECKPOINT": (".tabicl_model.model_store", "TABICL_V2_CHECKPOINT"),
    "resolve_tabicl_model_path": (".tabicl_model.model_store", "resolve_tabicl_model_path"),
    "TabICLModelMetadata": (".tabicl_model.service", "TabICLModelMetadata"),
    "TabICLTrainConfig": (".tabicl_model.service", "TabICLTrainConfig"),
    "load_tabicl_bundle": (".tabicl_model.service", "load_tabicl_bundle"),
    "predict_proba_matrix_chunked": (".tabicl_model.service", "predict_proba_matrix_chunked"),
    "predict_tabicl": (".tabicl_model.service", "predict_tabicl"),
    "save_tabicl_bundle": (".tabicl_model.service", "save_tabicl_bundle"),
    "train_tabicl": (".tabicl_model.service", "train_tabicl"),
    "fit_predict_tabicl": (".tabicl_model.runner", "fit_predict_tabicl"),
    "load_predict_tabicl": (".tabicl_model.runner", "load_predict_tabicl"),
    # lgbm_model
    "LGBMModelMetadata": (".lgbm_model.service", "LGBMModelMetadata"),
    "LGBMTrainConfig": (".lgbm_model.service", "LGBMTrainConfig"),
    "load_lgbm_bundle": (".lgbm_model.service", "load_lgbm_bundle"),
    "predict_lgbm": (".lgbm_model.service", "predict_lgbm"),
    "save_lgbm_bundle": (".lgbm_model.service", "save_lgbm_bundle"),
    "train_lgbm": (".lgbm_model.service", "train_lgbm"),
    "fit_predict_lgbm": (".lgbm_model.runner", "fit_predict_lgbm"),
    "fit_predict_lgbm_tuned": (".lgbm_model.runner", "fit_predict_lgbm_tuned"),
    "run_lgbm_worker": (".lgbm_model.runner", "run_lgbm_worker"),
    # benchmarks.benchmark
    "DEFAULT_SCALE_SPECS": (".benchmarks.benchmark", "DEFAULT_SCALE_SPECS"),
    "ScaleSpec": (".benchmarks.benchmark", "ScaleSpec"),
    "format_scale_comparison_report": (".benchmarks.benchmark", "format_scale_comparison_report"),
    "generate_sample_datasets": (".benchmarks.benchmark", "generate_sample_datasets"),
    "run_scale_comparison": (".benchmarks.benchmark", "run_scale_comparison"),
    # benchmarks.cpu_benchmark
    "DEFAULT_CPU_CASES": (".benchmarks.cpu_benchmark", "DEFAULT_CPU_CASES"),
    "CpuBenchCase": (".benchmarks.cpu_benchmark", "CpuBenchCase"),
    "format_cpu_benchmark_report": (".benchmarks.cpu_benchmark", "format_cpu_benchmark_report"),
    "run_cpu_benchmark": (".benchmarks.cpu_benchmark", "run_cpu_benchmark"),
    # benchmarks.credit_default
    "CREDIT_DEFAULT_CATEGORICAL_COLS": (".benchmarks.credit_default", "CREDIT_DEFAULT_CATEGORICAL_COLS"),
    "CREDIT_DEFAULT_EXPOSURE_COL": (".benchmarks.credit_default", "CREDIT_DEFAULT_EXPOSURE_COL"),
    "CREDIT_DEFAULT_FEATURE_COLS": (".benchmarks.credit_default", "CREDIT_DEFAULT_FEATURE_COLS"),
    "CREDIT_DEFAULT_TARGET_COL": (".benchmarks.credit_default", "CREDIT_DEFAULT_TARGET_COL"),
    "DEFAULT_CREDIT_TRAIN_SIZES": (".benchmarks.credit_default", "DEFAULT_CREDIT_TRAIN_SIZES"),
    "download_taiwan_credit_default": (".benchmarks.credit_default", "download_taiwan_credit_default"),
    "format_credit_default_report": (".benchmarks.credit_default", "format_credit_default_report"),
    "load_taiwan_credit_default": (".benchmarks.credit_default", "load_taiwan_credit_default"),
    "run_credit_default_benchmark": (".benchmarks.credit_default", "run_credit_default_benchmark"),
    # benchmarks.pipeline
    "run_oot_experiment": (".benchmarks.pipeline", "run_oot_experiment"),
    # benchmarks.real_bank
    "DEFAULT_REAL_BANK_TRAIN_SIZES": (".benchmarks.real_bank", "DEFAULT_REAL_BANK_TRAIN_SIZES"),
    "REAL_BANK_CATEGORICAL_COLS": (".benchmarks.real_bank", "REAL_BANK_CATEGORICAL_COLS"),
    "REAL_BANK_FEATURE_COLS": (".benchmarks.real_bank", "REAL_BANK_FEATURE_COLS"),
    "REAL_BANK_TARGET_COL": (".benchmarks.real_bank", "REAL_BANK_TARGET_COL"),
    "download_uci_bank_marketing": (".benchmarks.real_bank", "download_uci_bank_marketing"),
    "format_real_bank_report": (".benchmarks.real_bank", "format_real_bank_report"),
    "load_uci_bank_marketing": (".benchmarks.real_bank", "load_uci_bank_marketing"),
    "run_real_bank_benchmark": (".benchmarks.real_bank", "run_real_bank_benchmark"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
