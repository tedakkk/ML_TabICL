"""Offline tests for standalone TabICLv2-only training, serialization, and prediction."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from card_fee_tabicl import (
    TabICLTrainConfig,
    load_tabicl_bundle,
    predict_tabicl,
    save_tabicl_bundle,
    train_tabicl,
)
from card_fee_tabicl.tabicl_model import metadata_path_for

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_binary_df(n: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segment = rng.choice(["retail", "wealth", "student"], size=n)
    score = rng.normal(0.0, 1.0, size=n) + np.where(segment == "wealth", 0.9, -0.3)
    age = rng.integers(20, 68, size=n).astype(float)
    age[rng.random(n) < 0.08] = np.nan
    active = rng.choice([True, False], size=n)
    y = (score + 0.02 * (np.nan_to_num(age, nan=40.0) - 40.0) + rng.normal(0.0, 0.5, size=n) > 0.2).astype(int)
    y[0] = 0
    y[1] = 1
    return pd.DataFrame(
        {
            "row_id": [f"ID_{i:04d}" for i in range(n)],
            "segment": segment,
            "score": score,
            "age": age,
            "active": active,
            "target": y,
        }
    )


def _make_multiclass_df(n: int = 150, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    channel = rng.choice(["app", "branch", "web"], size=n)
    label = np.where(x1 > 0.45, "high", np.where(x1 < -0.45, "low", "mid"))
    label[0], label[1], label[2] = "low", "mid", "high"
    return pd.DataFrame(
        {
            "acct_id": [f"A_{i:03d}" for i in range(n)],
            "channel": channel,
            "x1": x1,
            "x2": x2,
            "tier": label,
        }
    )


def test_binary_train_save_reload_predict_and_no_lightgbm(tmp_path: Path) -> None:
    df = _make_binary_df(n=160, seed=7)
    train_df = df.iloc[:110].reset_index(drop=True)
    test_df = df.iloc[110:].reset_index(drop=True)
    model_path = tmp_path / "binary_tabicl.pkl"

    cfg = TabICLTrainConfig(
        device="cpu",
        n_estimators=2,
        batch_size=1,
        kv_cache="kv",
        score_chunk_size=20,
        allow_auto_download=False,
        seed=7,
    )
    train_out = train_tabicl(
        train_df,
        target_col="target",
        model_out=model_path,
        val_df=test_df,
        drop_cols=["row_id"],
        config=cfg,
    )
    assert model_path.is_file()
    assert train_out["metadata_path"] == metadata_path_for(model_path)
    assert train_out["metadata_path"].is_file()
    assert train_out["val_metrics"] is not None
    assert {"auc", "gini", "ks", "brier", "log_loss", "accuracy", "f1"}.issubset(train_out["val_metrics"])
    assert "lightgbm" not in sys.modules

    # Score labeled test set (reuses metrics path and keeps row_id + target).
    labeled_out_file = tmp_path / "preds_labeled.parquet"
    pred_labeled = predict_tabicl(
        test_df,
        model_path=model_path,
        output_path=labeled_out_file,
        device="cpu",
        batch_size=1,
        score_chunk_size=20,
    )
    assert labeled_out_file.is_file()
    assert pred_labeled["metrics"] is not None
    assert pred_labeled["metrics"]["auc"] == pytest.approx(train_out["val_metrics"]["auc"], abs=1e-6)
    preds_df = pred_labeled["predictions_df"]
    assert {"row_id", "target", "pred_proba", "predicted_class"}.issubset(preds_df.columns)
    assert len(preds_df) == len(test_df)

    # Score unlabeled copy and confirm probabilities match exactly.
    unlabeled_df = test_df.drop(columns=["target"])
    pred_unlabeled = predict_tabicl(
        unlabeled_df,
        model_path=model_path,
        device="cpu",
        batch_size=1,
        score_chunk_size=20,
    )
    assert pred_unlabeled["metrics"] is None
    assert np.allclose(
        pred_unlabeled["predictions_df"]["pred_proba"].to_numpy(),
        preds_df["pred_proba"].to_numpy(),
        atol=1e-6,
    )
    assert "lightgbm" not in sys.modules


def test_multiclass_train_and_predict(tmp_path: Path) -> None:
    df = _make_multiclass_df(n=150, seed=11)
    train_df = df.iloc[:105].reset_index(drop=True)
    test_df = df.iloc[105:].reset_index(drop=True)
    model_path = tmp_path / "multiclass_tabicl.pkl"

    train_out = train_tabicl(
        train_df,
        target_col="tier",
        model_out=model_path,
        val_size=0.2,
        drop_cols=["acct_id"],
        config=TabICLTrainConfig(
            device="cpu",
            n_estimators=2,
            batch_size=1,
            kv_cache="kv",
            score_chunk_size=25,
            allow_auto_download=False,
            seed=11,
        ),
    )
    assert train_out["runtime"]["n_classes"] == 3
    assert train_out["val_metrics"] is not None
    assert np.isfinite(train_out["val_metrics"]["macro_f1"])
    assert np.isfinite(train_out["val_metrics"]["log_loss"])

    pred_out = predict_tabicl(
        test_df,
        model_path=model_path,
        device="cpu",
        batch_size=1,
        score_chunk_size=15,
    )
    preds = pred_out["predictions_df"]
    proba_cols = [f"proba_{cls}" for cls in train_out["metadata"].classes]
    assert set(proba_cols).issubset(preds.columns)
    assert np.allclose(preds[proba_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)
    assert set(preds["predicted_class"].unique()).issubset(set(train_out["metadata"].classes))
    assert pred_out["metrics"] is not None
    assert np.isfinite(pred_out["metrics"]["macro_f1"])


def test_nullable_dtypes_unseen_categories_reordered_and_missing_feature(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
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
        }
    )
    model_path = tmp_path / "nullable_model.pkl"
    train_tabicl(
        train_df,
        target_col="y",
        model_out=model_path,
        config=TabICLTrainConfig(
            device="cpu",
            n_estimators=2,
            batch_size=1,
            kv_cache="kv",
            allow_auto_download=False,
            seed=3,
        ),
    )

    # Reordered columns, unseen category, and pd.NA values.
    pred_df = pd.DataFrame(
        {
            "flag": pd.Series([pd.NA, True, False, True], dtype="boolean"),
            "num_int": pd.Series([pd.NA, 4, 9, 12], dtype="Int64"),
            "cat_str": pd.Series(["UNSEEN_CAT", pd.NA, "a", "b"], dtype="string"),
        }
    )
    pred_out = predict_tabicl(pred_df, model_path=model_path, device="cpu", batch_size=1)
    assert len(pred_out["predictions_df"]) == 4
    assert "row_index" in pred_out["predictions_df"].columns
    assert np.isfinite(pred_out["predictions_df"]["pred_proba"].to_numpy()).all()

    with pytest.raises(ValueError, match="missing required feature columns"):
        predict_tabicl(pred_df.drop(columns=["num_int"]), model_path=model_path, device="cpu", batch_size=1)


@pytest.mark.parametrize("kv_mode,expected_cache", [("kv", "kv"), ("repr", "repr"), ("none", False)])
def test_kv_cache_modes_max_train_rows_and_cpu_safe_serialization(
    tmp_path: Path,
    kv_mode: str,
    expected_cache: bool | str,
) -> None:
    df = _make_binary_df(n=100, seed=17)
    train_df = df.iloc[:70].reset_index(drop=True)
    test_df = df.iloc[70:].reset_index(drop=True)
    model_path = tmp_path / f"model_{kv_mode}.pkl"

    out = train_tabicl(
        train_df,
        target_col="target",
        model_out=model_path,
        drop_cols=["row_id"],
        config=TabICLTrainConfig(
            device="cpu",
            n_estimators=2,
            batch_size=1,
            kv_cache=kv_mode,
            max_train_rows=40,
            score_chunk_size=12,
            allow_auto_download=False,
            seed=17,
        ),
    )
    assert out["runtime"]["train_rows_used"] == 40
    assert out["runtime"]["kv_cache"] == expected_cache

    pred_out = predict_tabicl(test_df, model_path=model_path, device="cpu", batch_size=1, score_chunk_size=12)
    assert len(pred_out["predictions_df"]) == len(test_df)
    assert np.isfinite(pred_out["predictions_df"]["pred_proba"].to_numpy()).all()

    if kv_mode == "kv":
        # Simulate saving a classifier whose .device was originally 'mps' and confirm pickle stores 'cpu'.
        clf, meta = load_tabicl_bundle(model_path, device="cpu")
        clf.device = "mps"
        resaved_path = tmp_path / "resaved_from_mps.pkl"
        save_tabicl_bundle(clf, meta, resaved_path, save_model_weights=False)
        assert clf.device == "mps"
        with resaved_path.open("rb") as fh:
            unpickled = pickle.load(fh)
        assert unpickled.device == "cpu"


def test_cli_train_and_predict_end_to_end_smoke(tmp_path: Path) -> None:
    sample_csv = _REPO_ROOT / "sample_data" / "card_fee_500.csv"
    model_path = tmp_path / "cli_model.pkl"
    train_metrics_path = tmp_path / "train_metrics.json"
    preds_path = tmp_path / "oot_preds.csv"
    pred_metrics_path = tmp_path / "pred_metrics.json"

    drop_cols = "card_id,customer_id,snapshot_month,auto_waiver_eligible,paid_af,retained_6m,post_fee_active,realized_af_hkd"

    train_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "train_tabicl.py"),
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
            "--max-train-rows",
            "80",
            "--device",
            "cpu",
            "--n-estimators",
            "2",
            "--batch-size",
            "1",
            "--kv-cache",
            "kv",
            "--score-chunk-size",
            "50",
            "--offline",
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
    assert metadata_path_for(model_path).is_file()
    assert train_metrics_path.is_file()
    train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
    assert 0.0 <= train_metrics["auc"] <= 1.0

    pred_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "predict_tabicl.py"),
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
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--score-chunk-size",
            "50",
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


def test_strict_module_import_isolation() -> None:
    checks = [
        (
            "import sys, card_fee_tabicl.common\n"
            "for m in ('torch', 'tabicl', 'lightgbm'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
        (
            "import sys, card_fee_tabicl.tabicl_model\n"
            "for m in ('lightgbm', 'card_fee_tabicl.lgbm_model', 'card_fee_tabicl.benchmarks'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
        (
            "import sys\n"
            "from card_fee_tabicl import train_tabicl, predict_tabicl\n"
            "for m in ('lightgbm', 'card_fee_tabicl.lgbm_model', 'card_fee_tabicl.benchmarks'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
        (
            "import sys, card_fee_tabicl.lgbm_model.runner\n"
            "for m in ('lightgbm', 'torch', 'tabicl', 'card_fee_tabicl.tabicl_model', 'card_fee_tabicl.benchmarks'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
        (
            "import sys, card_fee_tabicl.lgbm_model\n"
            "for m in ('torch', 'tabicl', 'card_fee_tabicl.tabicl_model', 'card_fee_tabicl.benchmarks'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
        (
            "import sys\n"
            "from card_fee_tabicl import train_lgbm, predict_lgbm\n"
            "for m in ('torch', 'tabicl', 'card_fee_tabicl.tabicl_model', 'card_fee_tabicl.benchmarks'):\n"
            "    assert m not in sys.modules, f'unexpected {m}'"
        ),
    ]
    for code in checks:
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
