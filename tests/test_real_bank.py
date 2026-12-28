"""Offline tests for UCI Bank Marketing loading hygiene and benchmark smoke execution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from card_fee_tabicl import (
    REAL_BANK_CATEGORICAL_COLS,
    REAL_BANK_FEATURE_COLS,
    REAL_BANK_TARGET_COL,
    load_uci_bank_marketing,
    run_real_bank_benchmark,
)


def _write_mock_uci_parquet(path: Path, n: int = 300, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int8)
    # Guarantee positives in both chronological train (first 80%) and OOT (last 20%).
    y[: int(n * 0.8)] = rng.binomial(1, 0.25, size=int(n * 0.8))
    y[int(n * 0.8) :] = rng.binomial(1, 0.30, size=n - int(n * 0.8))
    y[0] = 1
    y[1] = 0
    y[-1] = 1
    y[-2] = 0

    df = pd.DataFrame(
        {
            "row_order": np.arange(n, dtype=np.int32),
            "job": rng.choice(["admin.", "technician", "services", "unknown"], size=n),
            "marital": rng.choice(["married", "single", "divorced"], size=n),
            "education": rng.choice(["university.degree", "high.school", "unknown"], size=n),
            "default": rng.choice(["no", "unknown"], size=n),
            "housing": rng.choice(["yes", "no", "unknown"], size=n),
            "loan": rng.choice(["no", "yes"], size=n),
            "contact": rng.choice(["cellular", "telephone"], size=n),
            "month": rng.choice(["may", "jun", "aug", "nov"], size=n),
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], size=n),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], size=n),
            "age": rng.integers(20, 70, size=n),
            "duration": rng.integers(30, 600, size=n),  # Leakage column to be stripped.
            "campaign": rng.integers(1, 6, size=n),
            "pdays": rng.choice([999, 3, 6, 12], size=n, p=[0.8, 0.07, 0.07, 0.06]),
            "previous": rng.integers(0, 3, size=n),
            "emp.var.rate": rng.normal(0.0, 1.2, size=n),
            "cons.price.idx": rng.normal(93.5, 0.5, size=n),
            "cons.conf.idx": rng.normal(-40.0, 4.0, size=n),
            "euribor3m": rng.uniform(0.6, 5.0, size=n),
            "nr.employed": rng.uniform(4960.0, 5230.0, size=n),
            REAL_BANK_TARGET_COL: y,
        }
    )
    df.to_parquet(path, index=False)
    return path


def test_load_uci_bank_marketing_strips_duration_and_sets_dtypes(tmp_path: Path) -> None:
    parquet_path = _write_mock_uci_parquet(tmp_path / "mock_uci.parquet")
    loaded = load_uci_bank_marketing(parquet_path, auto_download=False)

    assert "duration" not in REAL_BANK_FEATURE_COLS
    assert "duration" not in loaded.columns
    assert loaded["pdays"].isna().any()
    assert not (loaded["pdays"] == 999).any()
    for col in REAL_BANK_CATEGORICAL_COLS:
        assert str(loaded[col].dtype) == "category"

    bad_path = tmp_path / "bad_uci.parquet"
    loaded.drop(columns=[REAL_BANK_FEATURE_COLS[0]]).to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_uci_bank_marketing(bad_path, auto_download=False)


def test_run_real_bank_benchmark_smoke(tmp_path: Path) -> None:
    parquet_path = _write_mock_uci_parquet(tmp_path / "mock_uci.parquet", n=300, seed=13)
    out = run_real_bank_benchmark(
        data_path=parquet_path,
        output_dir=tmp_path / "out",
        train_sizes=(80, None),
        include_chrono_oot=True,
        device="cpu",
        n_estimators=2,
        batch_size=1,
        tabicl_max_train_rows=100,
        auto_download_data=False,
        allow_auto_download=False,
        seed=13,
    )

    summary_csv = out["artifacts"]["summary_csv"]
    report_md = out["artifacts"]["report_md"]
    assert summary_csv.exists()
    assert report_md.exists()
    for key in (
        "tabicl_full_deciles",
        "lgbm_full_deciles",
        "lgbm_tuned_full_deciles",
        "blend_full_deciles",
        "tabicl_oot_deciles",
        "lgbm_oot_deciles",
        "lgbm_tuned_oot_deciles",
        "blend_oot_deciles",
        "full_scored_sample",
    ):
        assert key in out["artifacts"] and out["artifacts"][key].exists()

    summary_df = pd.read_csv(summary_csv)
    assert list(summary_df["regime"]) == ["80", "full", "chrono_oot"]

    by_regime = summary_df.set_index("regime")
    assert by_regime.loc["full", "tabicl_train_used"] == 100
    assert by_regime.loc["full", "lgbm_train_used"] > 100
    assert by_regime.loc["chrono_oot", "tabicl_train_used"] == 100
    assert by_regime.loc["chrono_oot", "lgbm_train_used"] > 100

    for col in (
        "tabicl_auc",
        "lgbm_auc",
        "lgbm_tuned_auc",
        "blend_auc",
        "tabicl_ks",
        "lgbm_ks",
        "lgbm_tuned_brier",
        "blend_brier",
        "top10_overlap",
        "tabicl_total_s",
        "lgbm_total_s",
        "lgbm_tuned_total_s",
    ):
        assert np.isfinite(summary_df[col]).all()
    assert "UCI Bank Marketing" in report_md.read_text(encoding="utf-8")
