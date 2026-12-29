"""Standalone LightGBM-only training, persistence, prediction, and evaluation service."""

from __future__ import annotations

import inspect
import json
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from ..common.evaluation import (
    build_predictions_frame,
    evaluate_classification,
    map_labels_to_indices,
    maybe_evaluate_predictions,
    resolve_positive_class,
    to_python_scalar,
)
from ..common.runtime import configure_cpu_threads
from ..common.tabular_io import (
    TabularSchema,
    infer_schema,
    metadata_path_for,
    prepare_features,
    write_tabular,
)
from ._worker import _TUNED_GRID

_METADATA_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LGBMTrainConfig:
    """Hyperparameter and runtime configuration for LightGBM-only training."""

    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int | None = None
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    reg_alpha: float = 0.0
    reg_lambda: float = 0.0
    tune: bool = False
    temporal_val: bool = False
    n_jobs: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class LGBMModelMetadata:
    """Sidecar JSON schema and provenance metadata for a saved LightGBM estimator."""

    format_version: int
    model_type: str
    feature_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    target_col: str
    classes: tuple[Any, ...]
    positive_class: Any | None
    n_train_rows: int
    n_estimators: int
    tuned: bool
    params: dict[str, Any]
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
            "model_type": self.model_type,
            "feature_cols": list(self.feature_cols),
            "categorical_cols": list(self.categorical_cols),
            "numeric_cols": list(self.numeric_cols),
            "target_col": self.target_col,
            "classes": [to_python_scalar(c) for c in self.classes],
            "positive_class": to_python_scalar(self.positive_class) if self.positive_class is not None else None,
            "n_train_rows": self.n_train_rows,
            "n_estimators": self.n_estimators,
            "tuned": self.tuned,
            "params": {k: to_python_scalar(v) for k, v in self.params.items()},
            "seed": self.seed,
            "trained_at_utc": self.trained_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LGBMModelMetadata:
        """Construct metadata from a parsed sidecar JSON object."""
        return cls(
            format_version=int(data["format_version"]),
            model_type=str(data["model_type"]),
            feature_cols=tuple(str(c) for c in data["feature_cols"]),
            categorical_cols=tuple(str(c) for c in data["categorical_cols"]),
            numeric_cols=tuple(str(c) for c in data["numeric_cols"]),
            target_col=str(data["target_col"]),
            classes=tuple(data["classes"]),
            positive_class=data.get("positive_class"),
            n_train_rows=int(data["n_train_rows"]),
            n_estimators=int(data["n_estimators"]),
            tuned=bool(data["tuned"]),
            params=dict(data.get("params") or {}),
            seed=int(data["seed"]),
            trained_at_utc=str(data["trained_at_utc"]),
        )


def _fit_lgbm_with_eval(
    clf: LGBMClassifier,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    eval_metric: str,
) -> None:
    callbacks = [early_stopping(30, verbose=False)]
    if "eval_X" in inspect.signature(clf.fit).parameters:
        clf.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val, eval_metric=eval_metric, callbacks=callbacks)
    else:
        clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric=eval_metric, callbacks=callbacks)


def _fit_tuned_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    seed: int,
    n_jobs: int,
    temporal_val: bool,
) -> tuple[LGBMClassifier, dict[str, Any], dict[str, Any]]:
    classes_preview = np.unique(y_train)
    n_classes = len(classes_preview)
    is_binary = n_classes == 2
    y_idx = map_labels_to_indices(y_train, classes_preview)
    eval_metric = "auc" if is_binary else "multi_logloss"
    score_name = "auc" if is_binary else "neg_log_loss"

    used_temporal = False
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    if temporal_val and len(X_train) >= 40:
        cut = int(len(X_train) * 0.8)
        if len(np.unique(y_idx[:cut])) == n_classes and len(np.unique(y_idx[cut:])) == n_classes:
            splits = [(np.arange(0, cut), np.arange(cut, len(X_train)))]
            used_temporal = True

    if not splits:
        min_cls = int(np.bincount(y_idx, minlength=n_classes).min())
        n_splits = 3 if min_cls >= 3 else 2
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(X_train, y_idx))

    best_score = float("-inf")
    best_cfg: dict[str, Any] = dict(_TUNED_GRID[0])
    best_iter = 50

    for cfg in _TUNED_GRID:
        fold_scores: list[float] = []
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
            X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_idx[tr_idx]
            X_va_f, y_va_f = X_train.iloc[val_idx], y_idx[val_idx]
            _fit_lgbm_with_eval(clf, X_tr_f, y_tr_f, X_va_f, y_va_f, eval_metric=eval_metric)
            p_va = np.asarray(clf.predict_proba(X_va_f), dtype=float)
            if is_binary:
                fold_scores.append(float(roc_auc_score(y_va_f, p_va[:, 1])))
            else:
                clipped = np.clip(p_va, 1e-15, 1.0 - 1e-15)
                normed = clipped / clipped.sum(axis=1, keepdims=True)
                fold_scores.append(float(-log_loss(y_va_f, normed, labels=list(range(n_classes)))))
            fold_iters.append(max(10, int(clf.best_iteration_ or 50)))

        mean_score = float(np.mean(fold_scores))
        if mean_score > best_score:
            best_score = mean_score
            best_cfg = dict(cfg)
            best_iter = max(10, int(round(float(np.mean(fold_iters)))))

    refit_cfg = dict(best_cfg)
    refit_cfg["min_child_samples"] = min(best_cfg["min_child_samples"], max(5, len(X_train) // 12))
    params: dict[str, Any] = {
        "n_estimators": best_iter,
        "learning_rate": 0.03,
        "subsample_freq": 1,
        **refit_cfg,
    }
    t_refit_0 = time.perf_counter()
    final_clf = LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1, **params)
    final_clf.fit(X_train, y_train)
    t_refit = time.perf_counter() - t_refit_0

    tune_meta: dict[str, Any] = {
        "val_score": best_score,
        "metric": score_name,
        "best_iter": best_iter,
        "refit_s": t_refit,
        "val_mode": "temporal" if used_temporal else "stratified_cv",
        **refit_cfg,
    }
    if is_binary:
        tune_meta["val_auc"] = best_score
    return final_clf, params, tune_meta


def _build_feature_importance_df(clf: LGBMClassifier, feature_cols: Sequence[str]) -> pd.DataFrame:
    booster = clf.booster_
    gain_imp = booster.feature_importance(importance_type="gain")
    split_imp = booster.feature_importance(importance_type="split")
    return (
        pd.DataFrame(
            {
                "feature": list(feature_cols),
                "gain": np.asarray(gain_imp, dtype=float),
                "split": np.asarray(split_imp, dtype=int),
            }
        )
        .sort_values(["gain", "split"], ascending=False)
        .reset_index(drop=True)
    )


def save_lgbm_bundle(
    clf: LGBMClassifier,
    metadata: LGBMModelMetadata,
    model_path: Path | str,
) -> tuple[Path, Path]:
    """Persist a fitted LGBMClassifier (protocol 5 pickle) and its sidecar JSON metadata."""
    model_file = Path(model_path)
    meta_file = metadata_path_for(model_file)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    with model_file.open("wb") as fh:
        pickle.dump(clf, fh, protocol=5)
    meta_file.write_text(json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8")
    return model_file, meta_file


def load_lgbm_bundle(
    model_path: Path | str,
    *,
    n_jobs: int | None = None,
) -> tuple[LGBMClassifier, LGBMModelMetadata]:
    """Load a saved LGBMClassifier and its sidecar schema/class metadata."""
    model_file = Path(model_path)
    meta_file = metadata_path_for(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"Saved LightGBM model file not found: {model_file}")
    if not meta_file.is_file():
        raise FileNotFoundError(f"Sidecar metadata file not found: {meta_file}")

    threads = configure_cpu_threads(n_jobs, configure_torch=False)
    with model_file.open("rb") as fh:
        clf = pickle.load(fh)
    if hasattr(clf, "set_params"):
        clf.set_params(n_jobs=threads)

    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    metadata = LGBMModelMetadata.from_dict(raw_meta)
    return clf, metadata


def train_lgbm(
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
    config: LGBMTrainConfig | None = None,
) -> dict[str, Any]:
    """Fit a LightGBM classifier, persist the bundle + sidecar metadata, and optionally validate."""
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

    cfg = config or LGBMTrainConfig()
    schema = infer_schema(
        train_df,
        target_col=target_col,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        drop_cols=drop_cols,
    )
    threads = configure_cpu_threads(cfg.n_jobs, configure_torch=False)

    if val_df is None and val_size > 0.0:
        try:
            fit_df, eval_df = train_test_split(
                train_df,
                test_size=val_size,
                stratify=train_df[target_col],
                random_state=cfg.seed,
            )
        except ValueError:
            fit_df, eval_df = train_test_split(
                train_df,
                test_size=val_size,
                random_state=cfg.seed,
            )
        fit_df = fit_df.reset_index(drop=True)
        eval_df = eval_df.reset_index(drop=True)
    else:
        fit_df = train_df.reset_index(drop=True)
        eval_df = val_df.reset_index(drop=True) if val_df is not None else None

    if fit_df[target_col].nunique() < 2:
        raise ValueError(
            f"Training split after holdout has fewer than 2 classes ({len(fit_df)} rows)."
        )

    X_train = prepare_features(fit_df, schema)
    y_train = fit_df[target_col].to_numpy()

    tune_meta: dict[str, Any] = {}
    t0 = time.perf_counter()
    if cfg.tune:
        clf, params, tune_meta = _fit_tuned_lgbm(
            X_train,
            y_train,
            seed=cfg.seed,
            n_jobs=threads,
            temporal_val=cfg.temporal_val,
        )
    else:
        min_child = (
            cfg.min_child_samples
            if cfg.min_child_samples is not None
            else max(5, min(20, len(fit_df) // 20))
        )
        params = {
            "n_estimators": cfg.n_estimators,
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "max_depth": cfg.max_depth,
            "min_child_samples": min_child,
            "subsample": cfg.subsample,
            "colsample_bytree": cfg.colsample_bytree,
            "reg_alpha": cfg.reg_alpha,
            "reg_lambda": cfg.reg_lambda,
        }
        if cfg.subsample < 1.0:
            params["subsample_freq"] = 1
        clf = LGBMClassifier(random_state=cfg.seed, n_jobs=threads, verbose=-1, **params)
        clf.fit(X_train, y_train)
    t_fit = time.perf_counter() - t0

    classes = tuple(to_python_scalar(c) for c in clf.classes_)
    resolved_pos = resolve_positive_class(classes, positive_class)
    feature_importance_df = _build_feature_importance_df(clf, schema.feature_cols)

    metadata = LGBMModelMetadata(
        format_version=_METADATA_FORMAT_VERSION,
        model_type="lightgbm",
        feature_cols=schema.feature_cols,
        categorical_cols=schema.categorical_cols,
        numeric_cols=schema.numeric_cols,
        target_col=schema.target_col,
        classes=classes,
        positive_class=resolved_pos,
        n_train_rows=int(len(fit_df)),
        n_estimators=int(params["n_estimators"]),
        tuned=bool(cfg.tune),
        params=params,
        seed=int(cfg.seed),
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    t_save_0 = time.perf_counter()
    saved_model, saved_meta = save_lgbm_bundle(clf, metadata, model_out)
    t_save = time.perf_counter() - t_save_0

    val_metrics: dict[str, Any] | None = None
    t_val_pred = 0.0
    if eval_df is not None and len(eval_df) > 0:
        if target_col not in eval_df.columns:
            raise ValueError(f"Validation dataset is missing target column {target_col!r}.")
        X_val = prepare_features(eval_df, schema)
        t_val_0 = time.perf_counter()
        val_proba = np.asarray(clf.predict_proba(X_val), dtype=float)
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
        "feature_importance_df": feature_importance_df,
        "tune_meta": tune_meta,
        "timings": {
            "fit_s": t_fit,
            "save_s": t_save,
            "val_predict_s": t_val_pred,
        },
        "runtime": {
            "threads": threads,
            "tuned": bool(cfg.tune),
            "n_estimators": metadata.n_estimators,
            "train_rows_used": int(len(fit_df)),
            "val_rows": int(len(eval_df)) if eval_df is not None else 0,
            "n_features": int(len(schema.feature_cols)),
            "n_classes": int(len(classes)),
        },
    }


def predict_lgbm(
    input_df: pd.DataFrame,
    *,
    model_path: Path | str,
    output_path: Path | str | None = None,
    id_cols: Sequence[str] | None = None,
    include_features: bool = False,
    threshold: float = 0.5,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Load a saved LightGBM bundle, score input_df, and optionally evaluate and save predictions."""
    t_load_0 = time.perf_counter()
    clf, metadata = load_lgbm_bundle(model_path, n_jobs=n_jobs)
    t_load = time.perf_counter() - t_load_0

    X = prepare_features(input_df, metadata.schema)
    t_pred_0 = time.perf_counter()
    if len(X) == 0:
        proba = np.empty((0, len(clf.classes_)), dtype=float)
    else:
        proba = np.asarray(clf.predict_proba(X), dtype=float)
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
            "threads": int(getattr(clf, "n_jobs", 1) or 1),
            "rows_scored": int(len(input_df)),
            "n_classes": int(len(classes)),
            "n_features": int(len(metadata.feature_cols)),
            "threshold": float(threshold),
        },
        "metadata": metadata,
    }


__all__ = [
    "LGBMModelMetadata",
    "LGBMTrainConfig",
    "evaluate_classification",
    "load_lgbm_bundle",
    "metadata_path_for",
    "predict_lgbm",
    "save_lgbm_bundle",
    "train_lgbm",
]
