"""TabICLv2 vs HistGradientBoosting out-of-time card annual fee pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from tabicl import TabICLClassifier

from .data import (
    FEATURE_COLS,
    METADATA_AND_TARGET_COLS,
    filter_eligible_pool,
    generate_card_fee_dataset,
    load_card_fee_dataset,
)
from .metrics import compare_predictions, evaluate_ranking, format_report
from .runtime import (
    configure_cpu_threads,
    predict_proba_chunked,
    resolve_kv_cache_mode,
    stratified_subsample,
)

TABICL_V2_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"

SCORED_META_COLS = [
    "card_id",
    "customer_id",
    "snapshot_month",
    "card_tier",
    "card_type",
    "billed_af_hkd",
    "y_pay_and_retain",
    "realized_af_hkd",
]


def _run_lgbm_worker(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
    mode: str = "default",
    temporal_val: bool = False,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Run LightGBM isolated on macOS (avoids Homebrew/PyTorch libomp crash) or lazily in-process elsewhere."""
    # ponytail: isolate LightGBM in a clean subprocess on darwin because loading Homebrew libomp alongside
    # PyTorch/sklearn bundled libomp segfaults or deadlocks with multi-threaded OpenMP.
    if sys.platform == "darwin":
        worker_script = Path(__file__).with_name("_lgbm_worker.py")
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            train_pq = tmp / "train.parquet"
            oot_pq = tmp / "oot.parquet"
            out_npy = tmp / "pred.npy"
            train_tmp = X_train.copy()
            train_tmp["__target__"] = y_train
            train_tmp.to_parquet(train_pq, index=False)
            X_oot.to_parquet(oot_pq, index=False)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(worker_script),
                    str(train_pq),
                    str(oot_pq),
                    str(out_npy),
                    str(seed),
                    str(n_jobs),
                    mode,
                    "1" if temporal_val else "0",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            p_lgbm = np.load(out_npy)
            return p_lgbm, float(payload["fit_s"]), float(payload["predict_s"]), dict(payload.get("meta") or {})

    if mode == "tuned":
        from ._lgbm_worker import fit_predict_lgbm_tuned_inprocess

        return fit_predict_lgbm_tuned_inprocess(
            X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, temporal_val=temporal_val
        )

    from ._lgbm_worker import fit_predict_lgbm_inprocess

    p_lgbm, t_fit, t_pred = fit_predict_lgbm_inprocess(X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs)
    return p_lgbm, t_fit, t_pred, {}


def _fit_predict_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, float, float]:
    """Run default LightGBM baseline."""
    p_lgbm, t_fit, t_pred, _ = _run_lgbm_worker(
        X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, mode="default"
    )
    return p_lgbm, t_fit, t_pred


def _fit_predict_lgbm_tuned(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
    temporal_val: bool = False,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Run regularized LightGBM tuned via early stopping (temporal tail or stratified CV)."""
    return _run_lgbm_worker(
        X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, mode="tuned", temporal_val=temporal_val
    )


def run_oot_experiment(
    n_train: int = 2400,
    n_oot: int = 2400,
    seed: int = 42,
    device: str | None = None,
    n_estimators: int = 4,
    output_dir: Path | str = Path("artifacts"),
    *,
    input_path: Path | str | None = None,
    batch_size: int = 2,
    kv_cache: bool | str = "auto",
    n_jobs: int | None = None,
    model_path: Path | str | None = None,
    allow_auto_download: bool = True,
    score_chunk_size: int = 2000,
    max_train_rows: int | None = None,
    save_model_path: Path | str | None = None,
    load_model_path: Path | str | None = None,
    save_model_weights: bool = False,
    skip_baseline: bool = False,
    scored_format: str = "csv",
    full_scored: bool = False,
) -> dict[str, Any]:
    """Run 2024 -> 2025 OOT experiment or PySpark Parquet/CSV batch scoring on CPU/GPU."""
    overlap = set(FEATURE_COLS) & set(METADATA_AND_TARGET_COLS)
    if overlap:
        raise ValueError(f"Feature/target leakage detected: {sorted(overlap)}")
    if scored_format not in {"csv", "parquet"}:
        raise ValueError(f"Unsupported scored_format={scored_format!r}. Expected 'csv' or 'parquet'.")

    threads = configure_cpu_threads(n_jobs)

    if input_path is not None:
        raw_df = load_card_fee_dataset(input_path)
    else:
        raw_df = generate_card_fee_dataset(n_train=n_train, n_oot=n_oot, seed=seed)

    eligible_df, pool_stats = filter_eligible_pool(raw_df)

    full_train_df = eligible_df[eligible_df["split"] == "train"].reset_index(drop=True)
    oot_df = eligible_df[eligible_df["split"] == "oot"].reset_index(drop=True)
    if len(oot_df) == 0:
        raise ValueError("No eligible rows found with split == 'oot'.")

    tabicl_train_df = full_train_df
    if load_model_path is None:
        if len(full_train_df) == 0:
            raise ValueError("No eligible rows found with split == 'train' and --load-model was not provided.")
        if "y_pay_and_retain" not in full_train_df.columns:
            raise ValueError("Training split requires 'y_pay_and_retain' column.")
        tabicl_train_df = stratified_subsample(full_train_df, "y_pay_and_retain", max_train_rows, seed=seed)

    X_oot = oot_df[FEATURE_COLS]
    billed_af_oot = pd.to_numeric(oot_df["billed_af_hkd"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    effective_model_path = model_path or os.environ.get("TABICL_MODEL_PATH")

    t0 = time.perf_counter()
    if load_model_path is not None:
        tabicl = TabICLClassifier.load(load_model_path, device=device)
        tabicl.batch_size = batch_size
        tabicl.n_jobs = threads
        t_fit = time.perf_counter() - t0
        resolved_kv: bool | str = getattr(tabicl, "cache_mode_", None) or False
    else:
        X_train = tabicl_train_df[FEATURE_COLS]
        y_train = tabicl_train_df["y_pay_and_retain"].to_numpy(dtype=int)
        resolved_kv = resolve_kv_cache_mode(
            kv_cache,
            n_train_rows=len(tabicl_train_df),
            n_oot_rows=len(oot_df),
            score_chunk_size=score_chunk_size,
            will_save_model=save_model_path is not None,
        )
        tabicl = TabICLClassifier(
            n_estimators=n_estimators,
            batch_size=batch_size,
            kv_cache=resolved_kv,
            model_path=effective_model_path,
            allow_auto_download=allow_auto_download,
            checkpoint_version=TABICL_V2_CHECKPOINT,
            device=device,
            random_state=seed,
            n_jobs=threads,
        )
        tabicl.fit(X_train, y_train)
        t_fit = time.perf_counter() - t0
        if save_model_path is not None:
            has_cache = bool(resolved_kv)
            tabicl.save(
                save_model_path,
                save_model_weights=save_model_weights,
                save_kv_cache=has_cache,
                save_training_data=not has_cache,
            )

    t1 = time.perf_counter()
    p_tabicl = predict_proba_chunked(tabicl, X_oot, chunk_size=score_chunk_size)
    t_pred = time.perf_counter() - t1

    p_lgbm: np.ndarray | None = None
    expected_af_lgbm: np.ndarray | None = None
    t_lgbm_fit = 0.0
    t_lgbm_pred = 0.0
    p_hgb: np.ndarray | None = None
    t_hgb = 0.0
    has_baseline_train = (
        not skip_baseline and len(full_train_df) > 0 and "y_pay_and_retain" in full_train_df.columns
    )
    if has_baseline_train:
        X_train_full = full_train_df[FEATURE_COLS]
        y_train_full = full_train_df["y_pay_and_retain"].to_numpy(dtype=int)

        p_lgbm, t_lgbm_fit, t_lgbm_pred = _fit_predict_lgbm(
            X_train_full, y_train_full, X_oot, seed=seed, n_jobs=threads
        )
        expected_af_lgbm = p_lgbm * billed_af_oot

        hgb = HistGradientBoostingClassifier(
            categorical_features="from_dtype",
            random_state=seed,
        )
        t2 = time.perf_counter()
        hgb.fit(X_train_full, y_train_full)
        p_hgb = hgb.predict_proba(X_oot)[:, 1]
        t_hgb = time.perf_counter() - t2

    # ponytail: single-model expected AF (P * billed_AF) ranks fee revenue without churn LTV;
    # upgrade to dual-model ENV = P(Pay)*AF - P(Churn|Charge)*LTV and A/B Uplift when control data exists.
    expected_af_tabicl = p_tabicl * billed_af_oot

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    results: list[dict[str, Any]] = []
    pred_cmp: dict[str, float] | None = None
    report_md = ""
    can_eval = (
        "y_pay_and_retain" in oot_df.columns
        and oot_df["y_pay_and_retain"].notna().all()
        and len(np.unique(oot_df["y_pay_and_retain"].to_numpy(dtype=int))) >= 2
    )
    if can_eval:
        y_oot = oot_df["y_pay_and_retain"].to_numpy(dtype=int)
        if "realized_af_hkd" in oot_df.columns:
            realized_af_oot = oot_df["realized_af_hkd"].to_numpy(dtype=float)
        else:
            realized_af_oot = np.where(y_oot == 1, billed_af_oot, 0.0)

        results = [
            evaluate_ranking("TabICLv2 (Prob)", y_oot, p_tabicl, realized_af_oot),
            evaluate_ranking("TabICLv2 (Expected AF)", y_oot, expected_af_tabicl, realized_af_oot),
        ]
        lgbm_prob_res: dict[str, Any] | None = None
        lgbm_exp_res: dict[str, Any] | None = None
        if p_lgbm is not None and expected_af_lgbm is not None:
            lgbm_prob_res = evaluate_ranking("LightGBM (Prob)", y_oot, p_lgbm, realized_af_oot)
            lgbm_exp_res = evaluate_ranking("LightGBM (Expected AF)", y_oot, expected_af_lgbm, realized_af_oot)
            results.extend([lgbm_prob_res, lgbm_exp_res])
            pred_cmp = compare_predictions(y_oot, p_tabicl, p_lgbm)
        if p_hgb is not None:
            results.append(evaluate_ranking("HistGBDT Baseline (Prob)", y_oot, p_hgb, realized_af_oot))

        report_md = format_report(results, pool_stats, prediction_comparison=pred_cmp)
        report_path = out_path / "report.md"
        prob_deciles_path = out_path / "tabicl_prob_deciles.csv"
        exp_af_deciles_path = out_path / "tabicl_expected_af_deciles.csv"

        report_path.write_text(report_md, encoding="utf-8")
        results[0]["decile_df"].to_csv(prob_deciles_path, index=False)
        results[1]["decile_df"].to_csv(exp_af_deciles_path, index=False)
        artifacts["report"] = report_path
        artifacts["tabicl_prob_deciles"] = prob_deciles_path
        artifacts["tabicl_expected_af_deciles"] = exp_af_deciles_path
        if lgbm_prob_res is not None and lgbm_exp_res is not None:
            lgbm_prob_path = out_path / "lgbm_prob_deciles.csv"
            lgbm_exp_path = out_path / "lgbm_expected_af_deciles.csv"
            lgbm_prob_res["decile_df"].to_csv(lgbm_prob_path, index=False)
            lgbm_exp_res["decile_df"].to_csv(lgbm_exp_path, index=False)
            artifacts["lgbm_prob_deciles"] = lgbm_prob_path
            artifacts["lgbm_expected_af_deciles"] = lgbm_exp_path

    meta_cols = [c for c in SCORED_META_COLS if c in oot_df.columns]
    scored = oot_df[meta_cols].copy()
    scored["p_tabicl"] = p_tabicl
    scored["expected_af_tabicl"] = expected_af_tabicl
    if p_lgbm is not None and expected_af_lgbm is not None:
        scored["p_lgbm"] = p_lgbm
        scored["expected_af_lgbm"] = expected_af_lgbm
        scored["p_diff_tabicl_minus_lgbm"] = p_tabicl - p_lgbm
    if p_hgb is not None:
        scored["p_hgb"] = p_hgb

    scored_to_write = scored if full_scored else scored.head(200)
    scored_key = "oot_scored" if full_scored else "oot_scored_sample"
    scored_path = out_path / f"{scored_key}.{scored_format}"
    if scored_format == "parquet":
        scored_to_write.to_parquet(scored_path, index=False)
    else:
        scored_to_write.to_csv(scored_path, index=False)
    artifacts[scored_key] = scored_path

    if save_model_path is not None:
        artifacts["model"] = Path(save_model_path)

    return {
        "pool_stats": pool_stats,
        "timings": {
            "tabicl_fit_s": t_fit,
            "tabicl_predict_s": t_pred,
            "lgbm_fit_s": t_lgbm_fit,
            "lgbm_predict_s": t_lgbm_pred,
            "lgbm_total_s": t_lgbm_fit + t_lgbm_pred,
            "hgb_total_s": t_hgb,
        },
        "runtime": {
            "threads": threads,
            "device": str(getattr(tabicl, "device_", device or "auto")),
            "n_estimators": int(getattr(tabicl, "n_estimators", n_estimators)),
            "batch_size": batch_size,
            "kv_cache": resolved_kv,
            "score_chunk_size": score_chunk_size,
            "train_used": len(tabicl_train_df) if load_model_path is None else 0,
            "baseline_train_used": len(full_train_df) if has_baseline_train else 0,
            "oot_scored": len(oot_df),
        },
        "results": results,
        "prediction_comparison": pred_cmp,
        "report_md": report_md,
        "artifacts": artifacts,
    }
