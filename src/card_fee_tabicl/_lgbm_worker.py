"""Standalone LightGBM fit/predict worker (zero torch/card_fee_tabicl imports).

Invoked as a script path on macOS to avoid dual-libomp crashes between Homebrew
libomp (linked by LightGBM) and PyTorch/scikit-learn bundled libomp.
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

_TUNED_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "num_leaves": 7, "min_child_samples": 40, "colsample_bytree": 0.7, "subsample": 0.8, "reg_lambda": 10.0, "reg_alpha": 1.0},
    {"max_depth": 4, "num_leaves": 15, "min_child_samples": 30, "colsample_bytree": 0.7, "subsample": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.5},
    {"max_depth": 5, "num_leaves": 20, "min_child_samples": 25, "colsample_bytree": 0.8, "subsample": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1},
    {"max_depth": 6, "num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.8, "subsample": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
    {"max_depth": 4, "num_leaves": 12, "min_child_samples": 60, "colsample_bytree": 0.6, "subsample": 0.8, "reg_lambda": 15.0, "reg_alpha": 2.0},
    {"max_depth": 7, "num_leaves": 48, "min_child_samples": 15, "colsample_bytree": 0.85, "subsample": 0.85, "reg_lambda": 0.5, "reg_alpha": 0.0},
)


def _fit_with_eval(
    clf: LGBMClassifier,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> None:
    callbacks = [early_stopping(30, verbose=False)]
    if "eval_X" in inspect.signature(clf.fit).parameters:
        clf.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val, eval_metric="auc", callbacks=callbacks)
    else:
        clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="auc", callbacks=callbacks)


def fit_predict_lgbm_inprocess(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, float, float]:
    """Fit default LGBMClassifier and predict positive probabilities."""
    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=max(5, min(20, len(X_train) // 20)),
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    t_fit_0 = time.perf_counter()
    lgbm.fit(X_train, y_train)
    t_fit = time.perf_counter() - t_fit_0

    t_pred_0 = time.perf_counter()
    p_lgbm = np.asarray(lgbm.predict_proba(X_oot)[:, 1], dtype=float)
    t_pred = time.perf_counter() - t_pred_0
    return p_lgbm, t_fit, t_pred


def fit_predict_lgbm_tuned_inprocess(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
    temporal_val: bool = False,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Tune regularized LGBMClassifier with early stopping (temporal tail or stratified CV) and refit."""
    t_total_0 = time.perf_counter()
    y_arr = np.asarray(y_train, dtype=int)
    used_temporal = False
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    if temporal_val and len(X_train) >= 40:
        cut = int(len(X_train) * 0.8)
        if len(np.unique(y_arr[:cut])) >= 2 and len(np.unique(y_arr[cut:])) >= 2:
            splits = [(np.arange(0, cut), np.arange(cut, len(X_train)))]
            used_temporal = True

    if not splits:
        min_cls = int(np.bincount(y_arr, minlength=2).min())
        n_splits = 3 if min_cls >= 3 else 2
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(X_train, y_arr))

    best_auc = -1.0
    best_cfg: dict[str, Any] = dict(_TUNED_GRID[0])
    best_iter = 50

    for cfg in _TUNED_GRID:
        fold_aucs: list[float] = []
        fold_iters: list[int] = []
        for tr_idx, val_idx in splits:
            fold_cfg = dict(cfg)
            fold_cfg["min_child_samples"] = min(cfg["min_child_samples"], max(5, len(tr_idx) // 12))
            clf = LGBMClassifier(
                n_estimators=600,
                learning_rate=0.03,
                subsample_freq=1,
                random_state=seed,
                n_jobs=n_jobs,
                verbose=-1,
                **fold_cfg,
            )
            X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_arr[tr_idx]
            X_va_f, y_va_f = X_train.iloc[val_idx], y_arr[val_idx]
            _fit_with_eval(clf, X_tr_f, y_tr_f, X_va_f, y_va_f)
            p_va = np.asarray(clf.predict_proba(X_va_f)[:, 1], dtype=float)
            fold_aucs.append(float(roc_auc_score(y_va_f, p_va)))
            fold_iters.append(max(10, int(clf.best_iteration_ or 50)))

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_cfg = dict(cfg)
            best_iter = max(10, int(round(float(np.mean(fold_iters)))))

    refit_cfg = dict(best_cfg)
    refit_cfg["min_child_samples"] = min(best_cfg["min_child_samples"], max(5, len(X_train) // 12))
    t_refit_0 = time.perf_counter()
    final_clf = LGBMClassifier(
        n_estimators=best_iter,
        learning_rate=0.03,
        subsample_freq=1,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        **refit_cfg,
    )
    final_clf.fit(X_train, y_arr)
    t_refit = time.perf_counter() - t_refit_0
    t_fit = time.perf_counter() - t_total_0

    t_pred_0 = time.perf_counter()
    p_lgbm = np.asarray(final_clf.predict_proba(X_oot)[:, 1], dtype=float)
    t_pred = time.perf_counter() - t_pred_0

    meta: dict[str, Any] = {
        "val_auc": best_auc,
        "best_iter": best_iter,
        "refit_s": t_refit,
        "val_mode": "temporal" if used_temporal else "stratified_cv",
        **refit_cfg,
    }
    return p_lgbm, t_fit, t_pred, meta


def main(argv: list[str]) -> None:
    if len(argv) not in {6, 8}:
        raise SystemExit(
            "Usage: _lgbm_worker.py <train_parquet> <oot_parquet> <out_npy> <seed> <n_jobs> [mode temporal_val]"
        )
    train_parquet = Path(argv[1])
    oot_parquet = Path(argv[2])
    out_npy = Path(argv[3])
    seed = int(argv[4])
    n_jobs = int(argv[5])
    mode = argv[6].strip().lower() if len(argv) == 8 else "default"
    temporal_val = argv[7] == "1" if len(argv) == 8 else False

    train_df = pd.read_parquet(train_parquet)
    y_train = train_df.pop("__target__").to_numpy(dtype=int)
    X_oot = pd.read_parquet(oot_parquet)

    if mode == "tuned":
        p_lgbm, t_fit, t_pred, meta = fit_predict_lgbm_tuned_inprocess(
            train_df, y_train, X_oot, seed=seed, n_jobs=n_jobs, temporal_val=temporal_val
        )
    elif mode == "default":
        p_lgbm, t_fit, t_pred = fit_predict_lgbm_inprocess(
            train_df, y_train, X_oot, seed=seed, n_jobs=n_jobs
        )
        meta = {}
    else:
        raise SystemExit(f"Unsupported mode: {mode!r}. Expected 'default' or 'tuned'.")

    np.save(out_npy, p_lgbm)
    print(json.dumps({"fit_s": t_fit, "predict_s": t_pred, "meta": meta}))


if __name__ == "__main__":
    main(sys.argv)
