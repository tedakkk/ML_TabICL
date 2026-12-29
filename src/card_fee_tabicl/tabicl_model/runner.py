"""TabICLv2 fit/load/predict runners used by comparison benchmarks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier

from ..common.runtime import predict_proba_chunked, resolve_kv_cache_mode
from .model_store import TABICL_V2_CHECKPOINT, resolve_tabicl_model_path


def fit_predict_tabicl(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    *,
    seed: int,
    device: str | None,
    n_estimators: int,
    batch_size: int,
    kv_cache: bool | str,
    threads: int,
    score_chunk_size: int,
    model_path: Path | str | None,
    allow_auto_download: bool,
    save_model_path: Path | str | None = None,
    save_model_weights: bool = False,
) -> dict[str, Any]:
    """Fit TabICLv2, optionally save it, and return chunked positive-class probabilities."""
    effective_model_path = resolve_tabicl_model_path(model_path)
    resolved_kv = resolve_kv_cache_mode(
        kv_cache,
        n_train_rows=len(X_train),
        n_oot_rows=len(X_eval),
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

    t0 = time.perf_counter()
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
    probs = predict_proba_chunked(tabicl, X_eval, chunk_size=score_chunk_size)
    t_pred = time.perf_counter() - t1

    return {
        "clf": tabicl,
        "probs": probs,
        "fit_s": t_fit,
        "predict_s": t_pred,
        "kv_cache": resolved_kv,
        "device": str(getattr(tabicl, "device_", device or "auto")),
    }


def load_predict_tabicl(
    load_model_path: Path | str,
    X_eval: pd.DataFrame,
    *,
    device: str | None,
    batch_size: int,
    threads: int,
    score_chunk_size: int,
) -> dict[str, Any]:
    """Load a saved TabICLClassifier and return chunked positive-class probabilities."""
    t0 = time.perf_counter()
    tabicl = TabICLClassifier.load(load_model_path, device=device)
    tabicl.batch_size = batch_size
    tabicl.n_jobs = threads
    t_load = time.perf_counter() - t0
    resolved_kv: bool | str = getattr(tabicl, "cache_mode_", None) or False

    t1 = time.perf_counter()
    probs = predict_proba_chunked(tabicl, X_eval, chunk_size=score_chunk_size)
    t_pred = time.perf_counter() - t1

    return {
        "clf": tabicl,
        "probs": probs,
        "fit_s": t_load,
        "predict_s": t_pred,
        "kv_cache": resolved_kv,
        "device": str(getattr(tabicl, "device_", device or "auto")),
    }
