"""Standalone TabICLv2-only training, persistence, prediction, and evaluation service."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier

from ..common.evaluation import (
    build_predictions_frame,
    evaluate_classification,
    maybe_evaluate_predictions,
    resolve_positive_class,
    to_python_scalar,
)
from ..common.runtime import configure_cpu_threads, resolve_kv_cache_mode, stratified_subsample
from ..common.tabular_io import (
    TabularSchema,
    infer_schema,
    metadata_path_for,
    prepare_features,
    write_tabular,
)
from .model_store import TABICL_V2_CHECKPOINT, resolve_tabicl_model_path

_METADATA_FORMAT_VERSION = 1


@dataclass(frozen=True)
class TabICLTrainConfig:
    """Runtime and persistence configuration for TabICLv2-only training."""

    device: str | None = None
    n_estimators: int = 4
    batch_size: int = 2
    kv_cache: bool | str = "auto"
    n_jobs: int | None = None
    model_path: Path | str | None = None
    allow_auto_download: bool = True
    max_train_rows: int | None = None
    score_chunk_size: int = 2000
    save_model_weights: bool = False
    seed: int = 42


@dataclass(frozen=True)
class TabICLModelMetadata:
    """Sidecar JSON schema and provenance metadata for a saved TabICLv2 estimator."""

    format_version: int
    checkpoint_version: str
    feature_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    target_col: str
    classes: tuple[Any, ...]
    positive_class: Any | None
    n_train_rows: int
    n_estimators: int
    kv_cache: bool | str
    save_model_weights: bool
    seed: int
    trained_at_utc: str

    @property
    def schema(self) -> TabularSchema:
        """Return the feature/target schema needed for prediction-time preparation."""
        return TabularSchema(
            feature_cols=self.feature_cols,
            categorical_cols=self.categorical_cols,
            numeric_cols=self.numeric_cols,
            target_col=self.target_col,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "format_version": self.format_version,
            "checkpoint_version": self.checkpoint_version,
            "feature_cols": list(self.feature_cols),
            "categorical_cols": list(self.categorical_cols),
            "numeric_cols": list(self.numeric_cols),
            "target_col": self.target_col,
            "classes": [to_python_scalar(c) for c in self.classes],
            "positive_class": to_python_scalar(self.positive_class) if self.positive_class is not None else None,
            "n_train_rows": self.n_train_rows,
            "n_estimators": self.n_estimators,
            "kv_cache": self.kv_cache,
            "save_model_weights": self.save_model_weights,
            "seed": self.seed,
            "trained_at_utc": self.trained_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TabICLModelMetadata:
        """Construct metadata from a parsed sidecar JSON object."""
        return cls(
            format_version=int(data["format_version"]),
            checkpoint_version=str(data["checkpoint_version"]),
            feature_cols=tuple(str(c) for c in data["feature_cols"]),
            categorical_cols=tuple(str(c) for c in data["categorical_cols"]),
            numeric_cols=tuple(str(c) for c in data["numeric_cols"]),
            target_col=str(data["target_col"]),
            classes=tuple(data["classes"]),
            positive_class=data.get("positive_class"),
            n_train_rows=int(data["n_train_rows"]),
            n_estimators=int(data["n_estimators"]),
            kv_cache=data["kv_cache"],
            save_model_weights=bool(data["save_model_weights"]),
            seed=int(data["seed"]),
            trained_at_utc=str(data["trained_at_utc"]),
        )


def predict_proba_matrix_chunked(
    clf: TabICLClassifier,
    X: pd.DataFrame,
    chunk_size: int | None = 2000,
) -> np.ndarray:
    """Run ``predict_proba`` in chunks returning the full ``(n_samples, n_classes)`` probability matrix."""
    if len(X) == 0:
        return np.empty((0, len(clf.classes_)), dtype=float)
    if chunk_size is None or chunk_size <= 0 or len(X) <= chunk_size:
        return np.asarray(clf.predict_proba(X), dtype=float)
    chunks = [
        np.asarray(clf.predict_proba(X.iloc[start : start + chunk_size]), dtype=float)
        for start in range(0, len(X), chunk_size)
    ]
    return np.vstack(chunks)


def save_tabicl_bundle(
    clf: TabICLClassifier,
    metadata: TabICLModelMetadata,
    model_path: Path | str,
    *,
    save_model_weights: bool = False,
) -> tuple[Path, Path]:
    """Persist a fitted TabICLClassifier (with CPU-safe device state) and its sidecar JSON metadata."""
    model_file = Path(model_path)
    meta_file = metadata_path_for(model_file)
    model_file.parent.mkdir(parents=True, exist_ok=True)

    has_cache = getattr(clf, "model_kv_cache_", None) is not None
    # Work around TabICLBaseEstimator.__setstate__ resolving self.device before load(device=...)
    # runs; forcing device='cpu' during serialization guarantees safe cross-device reload on CPU pods.
    orig_device = clf.device
    try:
        clf.device = "cpu"
        clf.save(
            model_file,
            save_model_weights=save_model_weights,
            save_kv_cache=has_cache,
            save_training_data=not has_cache,
        )
    finally:
        clf.device = orig_device

    meta_file.write_text(json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8")
    return model_file, meta_file


def load_tabicl_bundle(
    model_path: Path | str,
    *,
    device: str | None = None,
    batch_size: int | None = None,
    n_jobs: int | None = None,
) -> tuple[TabICLClassifier, TabICLModelMetadata]:
    """Load a saved TabICLClassifier and its sidecar schema/class metadata."""
    model_file = Path(model_path)
    meta_file = metadata_path_for(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"Saved TabICLv2 model file not found: {model_file}")
    if not meta_file.is_file():
        raise FileNotFoundError(f"Sidecar metadata file not found: {meta_file}")

    threads = configure_cpu_threads(n_jobs)
    clf = TabICLClassifier.load(model_file, device=device)
    if batch_size is not None:
        clf.batch_size = batch_size
    clf.n_jobs = threads

    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    metadata = TabICLModelMetadata.from_dict(raw_meta)
    return clf, metadata


def train_tabicl(
    train_df: pd.DataFrame,
    *,
    target_col: str,
    model_out: Path | str,
    val_df: pd.DataFrame | None = None,
    val_size: float = 0.0,
    feature_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    drop_cols: Sequence[str] | None = None,
    positive_class: Any | None = None,
    config: TabICLTrainConfig | None = None,
) -> dict[str, Any]:
    """Fit a TabICLv2 classifier, persist the bundle + sidecar metadata, and optionally validate."""
    if len(train_df) == 0:
        raise ValueError("train_df must contain at least one row.")
    if target_col not in train_df.columns:
        raise ValueError(f"Target column {target_col!r} not found in train_df.")
    if train_df[target_col].isna().any():
        raise ValueError(f"Target column {target_col!r} in train_df contains missing values.")
    if train_df[target_col].nunique() < 2:
        raise ValueError(f"Target column {target_col!r} must contain at least 2 distinct classes.")
    if val_df is not None and val_size > 0.0:
        raise ValueError("Specify either val_df or val_size > 0, not both.")
    if not (0.0 <= val_size < 1.0):
        raise ValueError(f"val_size must be in [0.0, 1.0), got {val_size!r}.")

    cfg = config or TabICLTrainConfig()
    schema = infer_schema(
        train_df,
        target_col=target_col,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        drop_cols=drop_cols,
    )
    threads = configure_cpu_threads(cfg.n_jobs)

    if val_df is None and val_size > 0.0:
        try:
            fit_pool_df, eval_df = train_test_split(
                train_df,
                test_size=val_size,
                stratify=train_df[target_col],
                random_state=cfg.seed,
            )
        except ValueError:
            fit_pool_df, eval_df = train_test_split(
                train_df,
                test_size=val_size,
                random_state=cfg.seed,
            )
        fit_pool_df = fit_pool_df.reset_index(drop=True)
        eval_df = eval_df.reset_index(drop=True)
    else:
        fit_pool_df = train_df.reset_index(drop=True)
        eval_df = val_df.reset_index(drop=True) if val_df is not None else None

    fit_df = stratified_subsample(fit_pool_df, target_col, cfg.max_train_rows, seed=cfg.seed)
    if fit_df[target_col].nunique() < 2:
        raise ValueError(
            f"Training context after split/subsampling has fewer than 2 classes ({len(fit_df)} rows)."
        )

    X_train = prepare_features(fit_df, schema)
    y_train = fit_df[target_col].to_numpy()

    effective_model_path = resolve_tabicl_model_path(cfg.model_path)
    resolved_kv = resolve_kv_cache_mode(
        cfg.kv_cache,
        n_train_rows=len(fit_df),
        n_oot_rows=len(eval_df) if eval_df is not None else 0,
        score_chunk_size=cfg.score_chunk_size,
        will_save_model=True,
    )

    clf = TabICLClassifier(
        n_estimators=cfg.n_estimators,
        batch_size=cfg.batch_size,
        kv_cache=resolved_kv,
        model_path=effective_model_path,
        allow_auto_download=cfg.allow_auto_download,
        checkpoint_version=TABICL_V2_CHECKPOINT,
        device=cfg.device,
        random_state=cfg.seed,
        n_jobs=threads,
    )
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    t_fit = time.perf_counter() - t0

    classes = tuple(to_python_scalar(c) for c in clf.classes_)
    resolved_pos = resolve_positive_class(classes, positive_class)
    actual_kv: bool | str = getattr(clf, "cache_mode_", None) or False

    metadata = TabICLModelMetadata(
        format_version=_METADATA_FORMAT_VERSION,
        checkpoint_version=TABICL_V2_CHECKPOINT,
        feature_cols=schema.feature_cols,
        categorical_cols=schema.categorical_cols,
        numeric_cols=schema.numeric_cols,
        target_col=schema.target_col,
        classes=classes,
        positive_class=resolved_pos,
        n_train_rows=int(len(fit_df)),
        n_estimators=int(getattr(clf, "n_estimators", cfg.n_estimators)),
        kv_cache=actual_kv,
        save_model_weights=bool(cfg.save_model_weights),
        seed=int(cfg.seed),
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    t_save_0 = time.perf_counter()
    saved_model, saved_meta = save_tabicl_bundle(
        clf,
        metadata,
        model_out,
        save_model_weights=cfg.save_model_weights,
    )
    t_save = time.perf_counter() - t_save_0

    val_metrics: dict[str, Any] | None = None
    t_val_pred = 0.0
    if eval_df is not None and len(eval_df) > 0:
        if target_col not in eval_df.columns:
            raise ValueError(f"Validation dataset is missing target column {target_col!r}.")
        X_val = prepare_features(eval_df, schema)
        t_val_0 = time.perf_counter()
        val_proba = predict_proba_matrix_chunked(clf, X_val, chunk_size=cfg.score_chunk_size)
        t_val_pred = time.perf_counter() - t_val_0
        val_metrics = evaluate_classification(
            eval_df[target_col],
            val_proba,
            classes,
            positive_class=resolved_pos,
        )

    return {
        "model_path": saved_model,
        "metadata_path": saved_meta,
        "metadata": metadata,
        "val_metrics": val_metrics,
        "timings": {
            "fit_s": t_fit,
            "save_s": t_save,
            "val_predict_s": t_val_pred,
        },
        "runtime": {
            "device": str(getattr(clf, "device_", cfg.device or "auto")),
            "threads": threads,
            "n_estimators": metadata.n_estimators,
            "batch_size": cfg.batch_size,
            "kv_cache": actual_kv,
            "score_chunk_size": cfg.score_chunk_size,
            "train_rows_available": int(len(fit_pool_df)),
            "train_rows_used": int(len(fit_df)),
            "val_rows": int(len(eval_df)) if eval_df is not None else 0,
            "n_features": int(len(schema.feature_cols)),
            "n_classes": int(len(classes)),
        },
    }


def predict_tabicl(
    input_df: pd.DataFrame,
    *,
    model_path: Path | str,
    output_path: Path | str | None = None,
    id_cols: Sequence[str] | None = None,
    include_features: bool = False,
    threshold: float = 0.5,
    device: str | None = None,
    batch_size: int | None = 2,
    score_chunk_size: int = 2000,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Load a saved TabICLv2 bundle, score input_df, and optionally evaluate and save predictions."""
    t_load_0 = time.perf_counter()
    clf, metadata = load_tabicl_bundle(
        model_path,
        device=device,
        batch_size=batch_size,
        n_jobs=n_jobs,
    )
    t_load = time.perf_counter() - t_load_0

    X = prepare_features(input_df, metadata.schema)
    t_pred_0 = time.perf_counter()
    proba = predict_proba_matrix_chunked(clf, X, chunk_size=score_chunk_size)
    t_pred = time.perf_counter() - t_pred_0

    classes = list(metadata.classes)
    predictions_df = build_predictions_frame(
        input_df,
        proba,
        feature_cols=metadata.feature_cols,
        classes=classes,
        positive_class=metadata.positive_class,
        id_cols=id_cols,
        include_features=include_features,
        threshold=threshold,
    )
    metrics = maybe_evaluate_predictions(
        input_df,
        proba,
        target_col=metadata.target_col,
        classes=classes,
        positive_class=metadata.positive_class,
        threshold=threshold,
    )

    written_path: Path | None = None
    if output_path is not None:
        written_path = write_tabular(predictions_df, output_path)

    return {
        "predictions_df": predictions_df,
        "output_path": written_path,
        "metrics": metrics,
        "timings": {
            "load_s": t_load,
            "predict_s": t_pred,
        },
        "runtime": {
            "device": str(getattr(clf, "device_", device or "auto")),
            "threads": int(getattr(clf, "n_jobs", 1) or 1),
            "batch_size": batch_size if batch_size is not None else getattr(clf, "batch_size", None),
            "score_chunk_size": score_chunk_size,
            "rows_scored": int(len(input_df)),
            "n_classes": int(len(classes)),
            "n_features": int(len(metadata.feature_cols)),
            "threshold": float(threshold),
        },
        "metadata": metadata,
    }


__all__ = [
    "TabICLModelMetadata",
    "TabICLTrainConfig",
    "evaluate_classification",
    "load_tabicl_bundle",
    "metadata_path_for",
    "predict_proba_matrix_chunked",
    "predict_tabicl",
    "save_tabicl_bundle",
    "train_tabicl",
]
