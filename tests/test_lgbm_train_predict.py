"""Offline isolated tests for standalone LightGBM-only training, serialization, and prediction.

Every execution test runs inside a fresh Python subprocess so it:
1. Never shares a process with PyTorch/TabICL (macOS dual-libomp safety).
2. Proves strictly that ``torch`` and ``tabicl`` are never imported.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_isolated(code: str, *args: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code, *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def test_binary_default_train_save_reload_predict_and_isolation(tmp_path: Path) -> None:
    code = """
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from card_fee_tabicl.lgbm_model import LGBMTrainConfig, metadata_path_for, predict_lgbm, train_lgbm

tmp = Path(sys.argv[1])
rng = np.random.default_rng(7)
n = 200
segment = rng.choice(["retail", "wealth", "student"], size=n)
score = rng.normal(0.0, 1.0, size=n) + np.where(segment == "wealth", 0.9, -0.3)
age = rng.integers(20, 68, size=n).astype(float)
age[rng.random(n) < 0.08] = np.nan
active = rng.choice([True, False], size=n)
y = (score + 0.02 * (np.nan_to_num(age, nan=40.0) - 40.0) + rng.normal(0.0, 0.5, size=n) > 0.2).astype(int)
y[0], y[1] = 0, 1
df = pd.DataFrame({
    "row_id": [f"ID_{i:04d}" for i in range(n)],
    "segment": segment,
    "score": score,
    "age": age,
    "active": active,
    "target": y,
})
train_df = df.iloc[:140].reset_index(drop=True)
test_df = df.iloc[140:].reset_index(drop=True)
model_path = tmp / "binary_lgbm.pkl"

train_out = train_lgbm(
    train_df,
    target_col="target",
    model_out=model_path,
    val_df=test_df,
    drop_cols=["row_id"],
    config=LGBMTrainConfig(n_estimators=50, learning_rate=0.05, num_leaves=15, n_jobs=2, seed=7),
)
assert model_path.is_file()
assert train_out["metadata_path"] == metadata_path_for(model_path)
assert train_out["metadata_path"].is_file()
assert train_out["val_metrics"] is not None
assert {"auc", "gini", "ks", "brier", "log_loss", "accuracy", "f1"}.issubset(train_out["val_metrics"])
fi = train_out["feature_importance_df"]
assert list(fi.columns) == ["feature", "gain", "split"]
assert set(fi["feature"]) == {"segment", "score", "age", "active"}
assert (fi["gain"].to_numpy()[:-1] >= fi["gain"].to_numpy()[1:]).all()
assert "torch" not in sys.modules and "tabicl" not in sys.modules

labeled_out = tmp / "preds_labeled.parquet"
pred_labeled = predict_lgbm(test_df, model_path=model_path, output_path=labeled_out, n_jobs=2)
assert labeled_out.is_file()
assert pred_labeled["metrics"] is not None
assert abs(pred_labeled["metrics"]["auc"] - train_out["val_metrics"]["auc"]) < 1e-6
preds_df = pred_labeled["predictions_df"]
assert {"row_id", "target", "pred_proba", "predicted_class"}.issubset(preds_df.columns)
assert len(preds_df) == len(test_df)

unlabeled_df = test_df.drop(columns=["target"])
pred_unlabeled = predict_lgbm(unlabeled_df, model_path=model_path, n_jobs=2)
assert pred_unlabeled["metrics"] is None
assert np.allclose(
    pred_unlabeled["predictions_df"]["pred_proba"].to_numpy(),
    preds_df["pred_proba"].to_numpy(),
    atol=1e-6,
)
empty_out = predict_lgbm(unlabeled_df.iloc[:0], model_path=model_path, n_jobs=2)
assert len(empty_out["predictions_df"]) == 0
assert "torch" not in sys.modules and "tabicl" not in sys.modules
print(json.dumps({"ok": True, "auc": train_out["val_metrics"]["auc"]}))
"""
    stdout = _run_isolated(code, str(tmp_path))
    payload = json.loads(stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert 0.0 <= payload["auc"] <= 1.0


def test_binary_tuned_train_and_predict(tmp_path: Path) -> None:
    code = """
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from card_fee_tabicl.lgbm_model import LGBMTrainConfig, predict_lgbm, train_lgbm

tmp = Path(sys.argv[1])
rng = np.random.default_rng(19)
n = 220
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
cat = rng.choice(["a", "b", "c"], size=n)
y = (x1 + 0.6 * (cat == "a") + rng.normal(0.0, 0.5, size=n) > 0.2).astype(int)
df = pd.DataFrame({"cat": cat, "x1": x1, "x2": x2, "target": y})
model_path = tmp / "tuned_lgbm.pkl"

train_out = train_lgbm(
    df,
    target_col="target",
    model_out=model_path,
    val_size=0.2,
    config=LGBMTrainConfig(tune=True, temporal_val=True, n_jobs=2, seed=19),
)
assert train_out["runtime"]["tuned"] is True
assert train_out["tune_meta"]["val_mode"] == "temporal"
assert train_out["tune_meta"]["metric"] == "auc"
assert train_out["tune_meta"]["best_iter"] >= 10
assert train_out["val_metrics"] is not None
assert 0.0 <= train_out["val_metrics"]["auc"] <= 1.0

pred_out = predict_lgbm(df.iloc[-40:], model_path=model_path, n_jobs=2)
assert len(pred_out["predictions_df"]) == 40
assert "torch" not in sys.modules and "tabicl" not in sys.modules
print(json.dumps({"ok": True}))
"""
    stdout = _run_isolated(code, str(tmp_path))
    assert json.loads(stdout.strip().splitlines()[-1])["ok"] is True


def test_multiclass_train_and_predict(tmp_path: Path) -> None:
    code = """
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from card_fee_tabicl.lgbm_model import LGBMTrainConfig, predict_lgbm, train_lgbm

tmp = Path(sys.argv[1])
rng = np.random.default_rng(11)
n = 180
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
channel = rng.choice(["app", "branch", "web"], size=n)
tier = np.where(x1 > 0.45, "high", np.where(x1 < -0.45, "low", "mid"))
tier[0], tier[1], tier[2] = "low", "mid", "high"
df = pd.DataFrame({"acct_id": [f"A_{i:03d}" for i in range(n)], "channel": channel, "x1": x1, "x2": x2, "tier": tier})
train_df = df.iloc[:135].reset_index(drop=True)
test_df = df.iloc[135:].reset_index(drop=True)
model_path = tmp / "mc_lgbm.pkl"

train_out = train_lgbm(
    train_df,
    target_col="tier",
    model_out=model_path,
    val_size=0.2,
    drop_cols=["acct_id"],
    config=LGBMTrainConfig(tune=True, n_jobs=2, seed=11),
)
assert train_out["runtime"]["n_classes"] == 3
assert train_out["tune_meta"]["metric"] == "neg_log_loss"
assert train_out["val_metrics"] is not None
assert np.isfinite(train_out["val_metrics"]["macro_f1"])
assert np.isfinite(train_out["val_metrics"]["log_loss"])

pred_out = predict_lgbm(test_df, model_path=model_path, n_jobs=2)
preds = pred_out["predictions_df"]
proba_cols = [f"proba_{cls}" for cls in train_out["metadata"].classes]
assert set(proba_cols).issubset(preds.columns)
assert np.allclose(preds[proba_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)
assert set(preds["predicted_class"].unique()).issubset(set(train_out["metadata"].classes))
assert pred_out["metrics"] is not None
assert "torch" not in sys.modules and "tabicl" not in sys.modules
print(json.dumps({"ok": True}))
"""
    stdout = _run_isolated(code, str(tmp_path))
    assert json.loads(stdout.strip().splitlines()[-1])["ok"] is True


def test_nullable_dtypes_unseen_categories_reordered_and_missing_feature(tmp_path: Path) -> None:
    code = """
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from card_fee_tabicl.lgbm_model import LGBMTrainConfig, predict_lgbm, train_lgbm

tmp = Path(sys.argv[1])
train_df = pd.DataFrame({
    "cat_str": pd.Series(
        ["a", "b", "a", "b", pd.NA, "a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a"],
        dtype="string",
    ),
    "num_int": pd.Series([1, 2, 3, pd.NA, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype="Int64"),
    "flag": pd.Series(
        [True, False, True, pd.NA, True, False, True, False, True, False, True, False, True, False, True, False],
        dtype="boolean",
    ),
    "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
})
model_path = tmp / "nullable_lgbm.pkl"
train_lgbm(
    train_df,
    target_col="y",
    model_out=model_path,
    config=LGBMTrainConfig(n_estimators=20, min_child_samples=2, n_jobs=2, seed=3),
)

pred_df = pd.DataFrame({
    "flag": pd.Series([pd.NA, True, False, True], dtype="boolean"),
    "num_int": pd.Series([pd.NA, 4, 9, 12], dtype="Int64"),
    "cat_str": pd.Series(["UNSEEN_CAT", pd.NA, "a", "b"], dtype="string"),
})
pred_out = predict_lgbm(pred_df, model_path=model_path, n_jobs=2)
assert len(pred_out["predictions_df"]) == 4
assert "row_index" in pred_out["predictions_df"].columns
assert np.isfinite(pred_out["predictions_df"]["pred_proba"].to_numpy()).all()

# Verify category alignment by name on single-category batch matching row 3 (flag=True, num_int=12, cat_str="b")
single_b = pd.DataFrame({
    "flag": pd.Series([True], dtype="boolean"),
    "num_int": pd.Series([12], dtype="Int64"),
    "cat_str": pd.Series(["b"], dtype="string"),
})
single_out = predict_lgbm(single_b, model_path=model_path, n_jobs=2)
assert np.isclose(
    single_out["predictions_df"]["pred_proba"].iloc[0],
    pred_out["predictions_df"]["pred_proba"].iloc[3],
    atol=1e-7,
)

try:
    predict_lgbm(pred_df.drop(columns=["num_int"]), model_path=model_path, n_jobs=2)
except ValueError as exc:
    assert "missing required feature columns" in str(exc)
else:
    raise AssertionError("Expected ValueError for missing feature column")

assert "torch" not in sys.modules and "tabicl" not in sys.modules
print(json.dumps({"ok": True}))
"""
    stdout = _run_isolated(code, str(tmp_path))
    assert json.loads(stdout.strip().splitlines()[-1])["ok"] is True


def test_cli_train_and_predict_end_to_end_smoke(tmp_path: Path) -> None:
    sample_csv = _REPO_ROOT / "sample_data" / "card_fee_500.csv"
    model_path = tmp_path / "cli_lgbm.pkl"
    train_metrics_path = tmp_path / "train_metrics.json"
    preds_path = tmp_path / "oot_preds.csv"
    pred_metrics_path = tmp_path / "pred_metrics.json"

    drop_cols = (
        "card_id,customer_id,snapshot_month,auto_waiver_eligible,"
        "paid_af,retained_6m,post_fee_active,realized_af_hkd"
    )

    train_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "train_lgbm.py"),
            "--train-data",
            str(sample_csv),
            "--target-col",
            "y_pay_and_retain",
            "--split-col",
            "split",
            "--train-split",
            "train",
            "--val-split",
            "oot",
            "--drop-cols",
            drop_cols,
            "--n-estimators",
            "50",
            "--n-jobs",
            "2",
            "--model-out",
            str(model_path),
            "--metrics-out",
            str(train_metrics_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Saved model:" in train_proc.stdout
    assert model_path.is_file()
    assert model_path.with_suffix(".meta.json").is_file()
    assert train_metrics_path.is_file()
    train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
    assert 0.0 <= train_metrics["auc"] <= 1.0

    pred_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "predict_lgbm.py"),
            "--model",
            str(model_path),
            "--input-data",
            str(sample_csv),
            "--split-col",
            "split",
            "--split-value",
            "oot",
            "--id-cols",
            "card_id,y_pay_and_retain",
            "--n-jobs",
            "2",
            "--output",
            str(preds_path),
            "--metrics-out",
            str(pred_metrics_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Saved predictions:" in pred_proc.stdout
    assert preds_path.is_file()
    assert pred_metrics_path.is_file()
    preds_df = pd.read_csv(preds_path)
    assert list(preds_df.columns) == ["card_id", "y_pay_and_retain", "pred_proba", "predicted_class"]
    pred_metrics = json.loads(pred_metrics_path.read_text(encoding="utf-8"))
    assert pred_metrics["auc"] == pytest.approx(train_metrics["auc"], abs=1e-6)
