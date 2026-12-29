"""LightGBM worker launchers shared by benchmarks (isolated on macOS)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def run_lgbm_worker(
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
        worker_script = Path(__file__).with_name("_worker.py")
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
        from ._worker import fit_predict_lgbm_tuned_inprocess

        return fit_predict_lgbm_tuned_inprocess(
            X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, temporal_val=temporal_val
        )

    from ._worker import fit_predict_lgbm_inprocess

    p_lgbm, t_fit, t_pred = fit_predict_lgbm_inprocess(X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs)
    return p_lgbm, t_fit, t_pred, {}


def fit_predict_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, float, float]:
    """Run default LightGBM baseline."""
    p_lgbm, t_fit, t_pred, _ = run_lgbm_worker(
        X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, mode="default"
    )
    return p_lgbm, t_fit, t_pred


def fit_predict_lgbm_tuned(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_oot: pd.DataFrame,
    *,
    seed: int,
    n_jobs: int,
    temporal_val: bool = False,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Run regularized LightGBM tuned via early stopping (temporal tail or stratified CV)."""
    return run_lgbm_worker(
        X_train, y_train, X_oot, seed=seed, n_jobs=n_jobs, mode="tuned", temporal_val=temporal_val
    )


_fit_predict_lgbm = fit_predict_lgbm
_fit_predict_lgbm_tuned = fit_predict_lgbm_tuned
