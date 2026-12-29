"""Generic tabular file I/O, schema inference, and model-safe feature preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

_PICKLE_SUFFIXES = {".pkl", ".pickle", ".joblib"}


@dataclass(frozen=True)
class TabularSchema:
    """Feature and target schema persisted alongside a trained model."""

    feature_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    numeric_cols: tuple[str, ...]
    target_col: str


def metadata_path_for(model_path: Path | str) -> Path:
    """Return the sidecar metadata JSON path corresponding to a model pickle path."""
    path = Path(model_path)
    if path.suffix.lower() in _PICKLE_SUFFIXES:
        return path.with_suffix(".meta.json")
    return path.with_name(f"{path.name}.meta.json")


def read_tabular(path: str | Path) -> pd.DataFrame:
    """Read a Parquet/CSV file (including .csv.gz) or multi-part directory into a DataFrame."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Dataset path not found: {target}")

    if target.is_dir():
        parquet_files = sorted(
            f for f in target.rglob("*") if f.is_file() and f.suffix.lower() in {".parquet", ".pq"}
        )
        if parquet_files:
            return pd.read_parquet(target)
        csv_files = sorted(
            f
            for f in target.rglob("*")
            if f.is_file() and (f.suffix.lower() == ".csv" or "".join(f.suffixes[-2:]).lower() == ".csv.gz")
        )
        if csv_files:
            return pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        raise ValueError(f"No Parquet or CSV files found under directory: {target}")

    suffix = target.suffix.lower()
    suffixes = "".join(target.suffixes[-2:]).lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(target)
    if suffix == ".csv" or suffixes == ".csv.gz":
        return pd.read_csv(target)
    raise ValueError(f"Unsupported dataset format for {target}. Expected .parquet, .pq, .csv, or .csv.gz.")


def write_tabular(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to Parquet or CSV based on file suffix, creating parent directories."""
    out_path = Path(path)
    suffix = out_path.suffix.lower()
    if suffix not in {".parquet", ".pq", ".csv"}:
        raise ValueError(f"Unsupported output format for {out_path}. Expected .parquet, .pq, or .csv.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in {".parquet", ".pq"}:
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    return out_path


def _is_categorical_dtype(dtype: object) -> bool:
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
        return False
    return bool(pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype))


def infer_schema(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: Sequence[str] | None = None,
    categorical_cols: Sequence[str] | None = None,
    drop_cols: Sequence[str] | None = None,
) -> TabularSchema:
    """Infer categorical and numeric feature columns while validating target/feature separation."""
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in dataset columns: {list(df.columns)}")

    if feature_cols is not None:
        seen: set[str] = set()
        duplicates: list[str] = []
        for col in feature_cols:
            if col in seen:
                duplicates.append(col)
            seen.add(col)
        if duplicates:
            raise ValueError(f"Duplicate entries in feature_cols: {duplicates}")
        if target_col in seen:
            raise ValueError(f"Target column {target_col!r} cannot appear in feature_cols.")
        missing = [col for col in feature_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Requested feature_cols missing from dataset: {missing}")
        resolved_features = tuple(feature_cols)
    else:
        excluded = {target_col} | set(drop_cols or ())
        resolved_features = tuple(col for col in df.columns if col not in excluded)

    if not resolved_features:
        raise ValueError("No feature columns remain after excluding target_col and drop_cols.")

    explicit_cats: set[str] = set()
    if categorical_cols is not None:
        feature_set = set(resolved_features)
        unknown_cats = [col for col in categorical_cols if col not in feature_set]
        if unknown_cats:
            raise ValueError(f"categorical_cols must be a subset of feature_cols; unexpected: {unknown_cats}")
        explicit_cats = set(categorical_cols)

    resolved_cats: list[str] = []
    resolved_nums: list[str] = []
    for col in resolved_features:
        if col in explicit_cats or _is_categorical_dtype(df[col].dtype):
            resolved_cats.append(col)
        else:
            resolved_nums.append(col)

    return TabularSchema(
        feature_cols=resolved_features,
        categorical_cols=tuple(resolved_cats),
        numeric_cols=tuple(resolved_nums),
        target_col=target_col,
    )


def prepare_features(df: pd.DataFrame, schema: TabularSchema) -> pd.DataFrame:
    """Select and normalize features in schema order for safe TabICLv2/LightGBM fit/predict calls."""
    missing = [col for col in schema.feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required feature columns: {missing}")

    out = pd.DataFrame(index=df.index)
    cat_set = set(schema.categorical_cols)
    for col in schema.feature_cols:
        series = df[col]
        if col in cat_set:
            # Convert pandas nullable StringDtype/NA values to object np.nan before Categorical
            # so scikit-learn OrdinalEncoder inside TabICL does not crash on NAType vs str.
            mask = series.isna().to_numpy()
            vals = np.full(len(series), np.nan, dtype=object)
            if not mask.all():
                vals[~mask] = series.iloc[~mask].astype(str).to_numpy(dtype=object)
            out[col] = pd.Categorical(vals)
        elif pd.api.types.is_bool_dtype(series):
            out[col] = series.astype("float32")
        else:
            out[col] = pd.to_numeric(series, errors="raise").astype(np.float32)

    return out
