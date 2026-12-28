"""Offline tests for Taiwan Credit Card Default loading hygiene and 4-way benchmark smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from card_fee_tabicl import (
    CREDIT_DEFAULT_CATEGORICAL_COLS,
    CREDIT_DEFAULT_FEATURE_COLS,
    CREDIT_DEFAULT_TARGET_COL,
    load_taiwan_credit_default,
    run_credit_default_benchmark,
)


def _write_mock_credit_parquet(path: Path, n: int = 300, seed: int = 29) -> Path:
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.25, size=n).astype(np.int8)
    y[0] = 1
    y[1] = 0

    data: dict[str, object] = {
        "sex": rng.choice([1, 2], size=n),
        "education": rng.choice([1, 2, 3, 4], size=n),
        "marriage": rng.choice([1, 2, 3], size=n),
        "limit_bal": rng.choice([20_000, 50_000, 120_000, 250_000, 400_000], size=n),
        "age": rng.integers(21, 70, size=n),
        CREDIT_DEFAULT_TARGET_COL: y,
    }
    for m in (0, 2, 3, 4, 5, 6):
        data[f"pay_{m}"] = rng.choice([-2, -1, 0, 1, 2, 3], size=n)
    for i in range(1, 7):
        data[f"bill_amt{i}"] = rng.normal(40_000, 25_000, size=n).round(0)
        data[f"pay_amt{i}"] = np.abs(rng.normal(5_000, 4_000, size=n)).round(0)

    df = pd.DataFrame(data)
    df.to_parquet(path, index=False)
    return path


def test_load_taiwan_credit_default_dtypes_and_validation(tmp_path: Path) -> None:
    parquet_path = _write_mock_credit_parquet(tmp_path / "mock_credit.parquet")
    loaded = load_taiwan_credit_default(parquet_path, auto_download=False)

    assert len(loaded) == 300
    assert list(loaded.columns) == CREDIT_DEFAULT_FEATURE_COLS + [CREDIT_DEFAULT_TARGET_COL]
    assert np.issubdtype(loaded["limit_bal"].dtype, np.floating)
    for col in CREDIT_DEFAULT_CATEGORICAL_COLS:
        assert str(loaded[col].dtype) == "category"

    bad_path = tmp_path / "bad_credit.parquet"
    loaded.drop(columns=[CREDIT_DEFAULT_FEATURE_COLS[0]]).to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_taiwan_credit_default(bad_path, auto_download=False)


def test_run_credit_default_benchmark_smoke(tmp_path: Path) -> None:
    parquet_path = _write_mock_credit_parquet(tmp_path / "mock_credit.parquet", n=300, seed=31)
    out = run_credit_default_benchmark(
        data_path=parquet_path,
        output_dir=tmp_path / "out",
        train_sizes=(80, None),
        device="cpu",
        n_estimators=2,
        batch_size=1,
        tabicl_max_train_rows=100,
        auto_download_data=False,
        allow_auto_download=False,
        seed=31,
    )

    summary_csv = out["artifacts"]["summary_csv"]
    report_md = out["artifacts"]["report_md"]
    assert summary_csv.exists()
    assert report_md.exists()
    for key in (
        "tabicl_full_deciles",
        "lgbm_tuned_full_deciles",
        "blend_full_deciles",
        "full_scored_sample",
    ):
        assert key in out["artifacts"] and out["artifacts"][key].exists()

    summary_df = pd.read_csv(summary_csv)
    assert list(summary_df["regime"]) == ["80", "full"]
    by_regime = summary_df.set_index("regime")
    assert by_regime.loc["full", "tabicl_train_used"] == 100
    assert by_regime.loc["full", "lgbm_train_used"] > 100

    for col in (
        "tabicl_auc",
        "lgbm_auc",
        "lgbm_tuned_auc",
        "blend_auc",
        "tabicl_exp_risk_d10_lift",
        "lgbm_tuned_exp_risk_d10_lift",
        "blend_exp_risk_d10_lift",
        "tabicl_total_s",
        "lgbm_tuned_total_s",
    ):
        assert np.isfinite(summary_df[col]).all()
    assert "Taiwan Credit Card Default" in report_md.read_text(encoding="utf-8")
