"""Focused tests for multi-scale sample generation and TabICLv2 vs LightGBM comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from card_fee_tabicl import (
    CATEGORICAL_COLS,
    ScaleSpec,
    generate_sample_datasets,
    load_card_fee_dataset,
    run_oot_experiment,
    run_scale_comparison,
)


def test_generate_sample_datasets_and_reload(tmp_path: Path) -> None:
    specs = (
        ScaleSpec("tiny_csv", "10^2", 60, 60, "tiny.csv"),
        ScaleSpec("tiny_pq", "10^2", 80, 70, "tiny.parquet"),
    )
    files = generate_sample_datasets(sample_dir=tmp_path, scales=specs, seed=7)

    assert set(files) == {"tiny_csv", "tiny_pq"}
    for spec in specs:
        loaded = load_card_fee_dataset(files[spec.name])
        assert len(loaded) == spec.n_train + spec.n_oot
        for col in CATEGORICAL_COLS:
            assert str(loaded[col].dtype) == "category"


def test_pipeline_runs_lightgbm_and_caps_only_tabicl(tmp_path: Path) -> None:
    res = run_oot_experiment(
        n_train=300,
        n_oot=200,
        device="cpu",
        n_estimators=2,
        batch_size=1,
        max_train_rows=80,
        skip_baseline=False,
        allow_auto_download=False,
        seed=17,
        output_dir=tmp_path / "oot",
    )

    assert res["runtime"]["train_used"] == 80
    assert res["runtime"]["baseline_train_used"] > 80
    assert res["timings"]["lgbm_total_s"] >= 0.0
    assert "lgbm_prob_deciles" in res["artifacts"]
    assert "lgbm_expected_af_deciles" in res["artifacts"]

    scored = pd.read_csv(res["artifacts"]["oot_scored_sample"])
    assert {"p_lgbm", "expected_af_lgbm", "p_diff_tabicl_minus_lgbm"}.issubset(scored.columns)

    cmp = res["prediction_comparison"]
    assert cmp is not None
    assert cmp["mean_abs_diff"] >= 0.0
    assert 0.0 <= cmp["top10_overlap"] <= 1.0
    for val in cmp.values():
        assert np.isfinite(val)


def test_run_scale_comparison_smoke(tmp_path: Path) -> None:
    specs = (
        ScaleSpec("small", "10^2", 120, 120, "card_fee_small.csv"),
        ScaleSpec("medium", "10^2", 300, 300, "card_fee_medium.parquet"),
    )
    out = run_scale_comparison(
        sample_dir=tmp_path / "samples",
        output_dir=tmp_path / "out",
        scales=specs,
        device="cpu",
        n_estimators=2,
        batch_size=1,
        tabicl_max_train_rows=150,
        allow_auto_download=False,
        seed=23,
    )

    summary_csv = out["artifacts"]["summary_csv"]
    report_md = out["artifacts"]["report_md"]
    assert summary_csv.exists()
    assert report_md.exists()

    summary_df = pd.read_csv(summary_csv)
    assert len(summary_df) == 2
    for col in ("tabicl_auc", "lgbm_auc", "tabicl_ks", "lgbm_ks", "top10_overlap", "tabicl_total_s", "lgbm_total_s"):
        assert np.isfinite(summary_df[col]).all()
    assert "TabICLv2 vs LightGBM" in report_md.read_text(encoding="utf-8")
