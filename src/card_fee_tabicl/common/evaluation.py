"""Shared model-agnostic classification evaluation and prediction formatting helpers."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, log_loss, roc_auc_score, roc_curve


def to_python_scalar(val: Any) -> Any:
    """Convert NumPy scalar values to plain Python scalars for JSON serialization."""
    return val.item() if isinstance(val, np.generic) else val


def resolve_positive_class(classes: Sequence[Any], positive_class: Any | None) -> Any | None:
    """Resolve the positive class label for binary classification."""
    if len(classes) != 2:
        if positive_class is not None:
            raise ValueError(
                f"positive_class is only valid for binary classification (got {len(classes)} classes)."
            )
        return None
    if positive_class is None:
        return classes[-1]

    for cls_val in classes:
        if cls_val == positive_class and not (isinstance(cls_val, bool) ^ isinstance(positive_class, bool)):
            return cls_val

    str_matches = [cls_val for cls_val in classes if str(cls_val) == str(positive_class)]
    if len(str_matches) == 1:
        return str_matches[0]
    raise ValueError(f"positive_class={positive_class!r} does not match any fitted class in {list(classes)!r}.")


def map_labels_to_indices(y_values: pd.Series | np.ndarray, classes: Sequence[Any]) -> np.ndarray:
    """Map target label values onto integer indices matching ``classes``."""
    class_list = list(classes)
    exact_map: dict[tuple[bool, Any], int] = {
        (isinstance(cls_val, bool), cls_val): idx for idx, cls_val in enumerate(class_list)
    }
    str_to_indices: dict[str, list[int]] = {}
    for idx, cls_val in enumerate(class_list):
        str_to_indices.setdefault(str(cls_val), []).append(idx)

    indices: list[int] = []
    for raw in y_values:
        val = to_python_scalar(raw)
        if pd.isna(val):
            raise ValueError("Target labels contain missing values (NaN/NA).")
        key = (isinstance(val, bool), val)
        if key in exact_map:
            indices.append(exact_map[key])
            continue
        if isinstance(val, float) and val.is_integer():
            int_key = (False, int(val))
            if int_key in exact_map:
                indices.append(exact_map[int_key])
                continue
        matches = str_to_indices.get(str(val), [])
        if len(matches) == 1:
            indices.append(matches[0])
            continue
        raise ValueError(f"Label {val!r} does not match any fitted class in {class_list!r}.")

    return np.asarray(indices, dtype=int)


def evaluate_classification(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    classes: Sequence[Any],
    *,
    positive_class: Any | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary or multiclass classification metrics from predicted class probabilities."""
    class_list = [to_python_scalar(c) for c in classes]
    proba_arr = np.asarray(proba, dtype=float)
    y_idx = map_labels_to_indices(y_true, class_list)
    if proba_arr.shape != (len(y_idx), len(class_list)):
        raise ValueError(
            f"Probability matrix shape {proba_arr.shape} does not match "
            f"({len(y_idx)}, {len(class_list)})."
        )

    clipped = np.clip(proba_arr, 1e-15, 1.0 - 1e-15)
    normed = clipped / clipped.sum(axis=1, keepdims=True)
    loss = float(log_loss(y_idx, normed, labels=list(range(len(class_list)))))

    if len(class_list) == 2:
        resolved_pos = resolve_positive_class(class_list, positive_class)
        pos_idx = class_list.index(resolved_pos)
        p_pos = proba_arr[:, pos_idx]
        y_bin = (y_idx == pos_idx).astype(int)
        y_pred_bin = (p_pos >= threshold).astype(int)

        metrics: dict[str, Any] = {
            "n_samples": int(len(y_idx)),
            "n_classes": 2,
            "positive_class": to_python_scalar(resolved_pos),
            "threshold": float(threshold),
            "positive_rate": float(y_bin.mean()),
            "accuracy": float(np.mean(y_pred_bin == y_bin)),
            "log_loss": loss,
            "brier": float(brier_score_loss(y_bin, p_pos)),
            "f1": float(f1_score(y_bin, y_pred_bin, zero_division=0)),
        }
        if len(np.unique(y_bin)) >= 2:
            auc = float(roc_auc_score(y_bin, p_pos))
            fpr, tpr, _ = roc_curve(y_bin, p_pos)
            metrics["auc"] = auc
            metrics["gini"] = float(2.0 * auc - 1.0)
            metrics["ks"] = float(np.max(tpr - fpr))
        else:
            metrics["auc"] = None
            metrics["gini"] = None
            metrics["ks"] = None
        return metrics

    y_pred_idx = np.argmax(proba_arr, axis=1)
    return {
        "n_samples": int(len(y_idx)),
        "n_classes": int(len(class_list)),
        "accuracy": float(np.mean(y_pred_idx == y_idx)),
        "log_loss": loss,
        "macro_f1": float(f1_score(y_idx, y_pred_idx, average="macro", zero_division=0)),
    }


def build_predictions_frame(
    input_df: pd.DataFrame,
    proba: np.ndarray,
    *,
    feature_cols: Sequence[str],
    classes: Sequence[Any],
    positive_class: Any | None = None,
    id_cols: Sequence[str] | None = None,
    include_features: bool = False,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Build output predictions DataFrame preserving ID/metadata columns as requested."""
    feature_set = set(feature_cols)
    if include_features:
        predictions_df = input_df.copy().reset_index(drop=True)
    elif id_cols is not None:
        missing_ids = [col for col in id_cols if col not in input_df.columns]
        if missing_ids:
            raise ValueError(f"Requested id_cols missing from input dataset: {missing_ids}")
        predictions_df = input_df[list(id_cols)].copy().reset_index(drop=True)
    else:
        non_feature_cols = [col for col in input_df.columns if col not in feature_set]
        if non_feature_cols:
            predictions_df = input_df[non_feature_cols].copy().reset_index(drop=True)
        else:
            predictions_df = pd.DataFrame({"row_index": np.arange(len(input_df), dtype=int)})

    class_list = list(classes)
    if len(class_list) == 2:
        resolved_pos = resolve_positive_class(class_list, positive_class)
        pos_idx = class_list.index(resolved_pos)
        neg_class = class_list[1 - pos_idx]
        p_pos = proba[:, pos_idx]
        predictions_df["pred_proba"] = p_pos
        predictions_df["predicted_class"] = np.where(p_pos >= threshold, resolved_pos, neg_class)
    else:
        pred_idx = np.argmax(proba, axis=1) if len(proba) > 0 else np.array([], dtype=int)
        predictions_df["predicted_class"] = [class_list[i] for i in pred_idx]
        predictions_df["pred_proba"] = (
            proba[np.arange(len(proba)), pred_idx] if len(proba) > 0 else np.array([], dtype=float)
        )
        for idx, cls_val in enumerate(class_list):
            predictions_df[f"proba_{cls_val}"] = proba[:, idx]

    return predictions_df


def maybe_evaluate_predictions(
    input_df: pd.DataFrame,
    proba: np.ndarray,
    *,
    target_col: str,
    classes: Sequence[Any],
    positive_class: Any | None = None,
    threshold: float = 0.5,
) -> dict[str, Any] | None:
    """Evaluate predictions if ``target_col`` is present with non-null valid labels."""
    if target_col not in input_df.columns or len(input_df) == 0 or not input_df[target_col].notna().all():
        return None
    try:
        return evaluate_classification(
            input_df[target_col],
            proba,
            classes,
            positive_class=positive_class,
            threshold=threshold,
        )
    except ValueError:
        return None
