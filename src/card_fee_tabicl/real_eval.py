"""Shared 4-way real-data evaluator: TabICLv2, LGBM-Default, LGBM-Tuned, and Blend 50/50."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from tabicl import TabICLClassifier

from .metrics import compare_predictions, evaluate_ranking
from .model_store import TABICL_V2_CHECKPOINT, resolve_tabicl_model_path
from .pipeline import _fit_predict_lgbm, _fit_predict_lgbm_tuned
from .runtime import predict_proba_chunked, resolve_kv_cache_mode, stratified_subsample


def train_label_and_order(size: int | None, n_full: int) -> tuple[str, str]:
    """Return compact regime label and order-of-magnitude string for a training split size."""
    if size is None or size >= n_full:
        order = f"full ({round(n_full / 1000)}k)" if n_full >= 1000 else f"full ({n_full})"
        return "full", order
    label = f"{size // 1000}k" if size >= 1000 and size % 1000 == 0 else str(size)
    order = f"10^{len(str(size)) - 1}"
    return label, order


def evaluate_real_regime(
    *,
    regime: str,
    split_mode: str,
    order_label: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    exposure_col: str | None = None,
    temporal_val: bool = False,
    seed: int = 42,
    device: str | None = None,
    n_estimators: int = 4,
    batch_size: int = 2,
    kv_cache: bool | str = "auto",
    threads: int = 1,
    score_chunk_size: int = 2000,
    tabicl_max_train_rows: int | None = 10_000,
    model_path: Path | str | None = None,
    allow_auto_download: bool = True,
) -> dict[str, Any]:
    """Fit & evaluate TabICLv2, LGBM-Default, LGBM-Tuned, and 50/50 Blend on one train/test split."""
    tabicl_train_df = stratified_subsample(train_df, target_col, tabicl_max_train_rows, seed=seed)
    X_tab = tabicl_train_df[feature_cols]
    y_tab = tabicl_train_df[target_col].to_numpy(dtype=int)

    X_lgb = train_df[feature_cols]
    y_lgb = train_df[target_col].to_numpy(dtype=int)

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=int)

    exposure_vals: np.ndarray | None = None
    if exposure_col is not None:
        exposure_vals = pd.to_numeric(test_df[exposure_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        realized_value = np.where(y_test == 1, exposure_vals, 0.0)
    else:
        realized_value = y_test.astype(float)

    effective_model_path = resolve_tabicl_model_path(model_path)
    resolved_kv = resolve_kv_cache_mode(
        kv_cache,
        n_train_rows=len(tabicl_train_df),
        n_oot_rows=len(test_df),
        score_chunk_size=score_chunk_size,
        will_save_model=False,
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
    t0 = time.perf_counter()
    tabicl.fit(X_tab, y_tab)
    t_tab_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_tabicl = predict_proba_chunked(tabicl, X_test, chunk_size=score_chunk_size)
    t_tab_pred = time.perf_counter() - t1

    p_lgbm, t_lgb_fit, t_lgb_pred = _fit_predict_lgbm(X_lgb, y_lgb, X_test, seed=seed, n_jobs=threads)
    p_lgbm_tuned, t_tuned_fit, t_tuned_pred, tuned_meta = _fit_predict_lgbm_tuned(
        X_lgb, y_lgb, X_test, seed=seed, n_jobs=threads, temporal_val=temporal_val
    )
    p_blend = 0.5 * p_tabicl + 0.5 * p_lgbm_tuned

    tab_res = evaluate_ranking("TabICLv2 (Prob)", y_test, p_tabicl, realized_value)
    lgb_res = evaluate_ranking("LGBM-Default (Prob)", y_test, p_lgbm, realized_value)
    tuned_res = evaluate_ranking("LGBM-Tuned (Prob)", y_test, p_lgbm_tuned, realized_value)
    blend_res = evaluate_ranking("Blend 50/50 (Prob)", y_test, p_blend, realized_value)

    cmp_def = compare_predictions(y_test, p_tabicl, p_lgbm)
    cmp_tuned = compare_predictions(y_test, p_tabicl, p_lgbm_tuned)
    blend_brier = float(brier_score_loss(y_test, p_blend))

    tab_total = t_tab_fit + t_tab_pred
    lgb_total = t_lgb_fit + t_lgb_pred
    tuned_total = t_tuned_fit + t_tuned_pred

    row: dict[str, Any] = {
        "regime": regime,
        "split_mode": split_mode,
        "order": order_label,
        "train_available": len(train_df),
        "tabicl_train_used": len(tabicl_train_df),
        "lgbm_train_used": len(train_df),
        "test_rows": len(test_df),
        "train_pos_rate": float(y_lgb.mean()),
        "test_pos_rate": float(y_test.mean()),
        # Backward-compatible Default LightGBM & TabICLv2 keys
        "tabicl_auc": tab_res["auc"],
        "lgbm_auc": lgb_res["auc"],
        "delta_auc": tab_res["auc"] - lgb_res["auc"],
        "tabicl_gini": tab_res["gini"],
        "lgbm_gini": lgb_res["gini"],
        "tabicl_ks": tab_res["ks"],
        "lgbm_ks": lgb_res["ks"],
        "delta_ks": tab_res["ks"] - lgb_res["ks"],
        "tabicl_d10_lift": tab_res["top10_lift"],
        "lgbm_d10_lift": lgb_res["top10_lift"],
        "tabicl_top30_lift": tab_res["high_card_lift"],
        "lgbm_top30_lift": lgb_res["high_card_lift"],
        "tabicl_inversions": tab_res["inversions"],
        "lgbm_inversions": lgb_res["inversions"],
        "tabicl_gates": "PASS" if tab_res["gates_passed"] else "FAIL",
        "lgbm_gates": "PASS" if lgb_res["gates_passed"] else "FAIL",
        "tabicl_brier": cmp_def["tabicl_brier"],
        "lgbm_brier": cmp_def["lgbm_brier"],
        "mean_abs_diff": cmp_def["mean_abs_diff"],
        "pearson_r": cmp_def["pearson_r"],
        "spearman_rho": cmp_def["spearman_rho"],
        "top10_overlap": cmp_def["top10_overlap"],
        "tabicl_fit_s": t_tab_fit,
        "tabicl_predict_s": t_tab_pred,
        "tabicl_total_s": tab_total,
        "lgbm_fit_s": t_lgb_fit,
        "lgbm_predict_s": t_lgb_pred,
        "lgbm_total_s": lgb_total,
        "latency_ratio": tab_total / max(lgb_total, 1e-6),
        # Tuned LightGBM & Blend 50/50 keys
        "lgbm_tuned_auc": tuned_res["auc"],
        "delta_auc_vs_tuned": tab_res["auc"] - tuned_res["auc"],
        "lgbm_tuned_gini": tuned_res["gini"],
        "lgbm_tuned_ks": tuned_res["ks"],
        "delta_ks_vs_tuned": tab_res["ks"] - tuned_res["ks"],
        "lgbm_tuned_d10_lift": tuned_res["top10_lift"],
        "lgbm_tuned_top30_lift": tuned_res["high_card_lift"],
        "lgbm_tuned_inversions": tuned_res["inversions"],
        "lgbm_tuned_gates": "PASS" if tuned_res["gates_passed"] else "FAIL",
        "lgbm_tuned_brier": cmp_tuned["lgbm_brier"],
        "lgbm_tuned_fit_s": t_tuned_fit,
        "lgbm_tuned_refit_s": float(tuned_meta.get("refit_s", 0.0)),
        "lgbm_tuned_predict_s": t_tuned_pred,
        "lgbm_tuned_total_s": tuned_total,
        "lgbm_tuned_best_iter": int(tuned_meta.get("best_iter", 0)),
        "tuned_top10_overlap": cmp_tuned["top10_overlap"],
        "tuned_spearman_rho": cmp_tuned["spearman_rho"],
        "tuned_mean_abs_diff": cmp_tuned["mean_abs_diff"],
        "tuned_pearson_r": cmp_tuned["pearson_r"],
        "blend_auc": blend_res["auc"],
        "blend_gini": blend_res["gini"],
        "blend_ks": blend_res["ks"],
        "blend_d10_lift": blend_res["top10_lift"],
        "blend_top30_lift": blend_res["high_card_lift"],
        "blend_inversions": blend_res["inversions"],
        "blend_gates": "PASS" if blend_res["gates_passed"] else "FAIL",
        "blend_brier": blend_brier,
        "blend_gain_auc": blend_res["auc"] - max(tab_res["auc"], tuned_res["auc"]),
    }

    if exposure_vals is not None:
        tab_exp_res = evaluate_ranking("TabICLv2 (ExpRisk)", y_test, p_tabicl * exposure_vals, realized_value)
        tuned_exp_res = evaluate_ranking("LGBM-Tuned (ExpRisk)", y_test, p_lgbm_tuned * exposure_vals, realized_value)
        blend_exp_res = evaluate_ranking("Blend 50/50 (ExpRisk)", y_test, p_blend * exposure_vals, realized_value)
        row.update(
            {
                "tabicl_d10_exp_lift": tab_res["top10_af_lift"],
                "lgbm_tuned_d10_exp_lift": tuned_res["top10_af_lift"],
                "blend_d10_exp_lift": blend_res["top10_af_lift"],
                "tabicl_exp_risk_d10_lift": tab_exp_res["top10_af_lift"],
                "lgbm_tuned_exp_risk_d10_lift": tuned_exp_res["top10_af_lift"],
                "blend_exp_risk_d10_lift": blend_exp_res["top10_af_lift"],
            }
        )

    return {
        "row": row,
        "device": str(getattr(tabicl, "device_", device or "auto")),
        "tabicl_res": tab_res,
        "lgbm_res": lgb_res,
        "lgbm_tuned_res": tuned_res,
        "blend_res": blend_res,
        "p_tabicl": p_tabicl,
        "p_lgbm": p_lgbm,
        "p_lgbm_tuned": p_lgbm_tuned,
        "p_blend": p_blend,
        "lgbm_tuned_meta": tuned_meta,
        "test_df": test_df,
    }
