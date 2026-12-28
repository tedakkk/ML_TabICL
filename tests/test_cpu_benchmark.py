"""Offline tests for isolated pure-CPU CML benchmark runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from card_fee_tabicl import CpuBenchCase, generate_card_fee_dataset, run_cpu_benchmark


def test_run_cpu_benchmark_isolated_rss_and_outputs(tmp_path: Path) -> None:
    raw = generate_card_fee_dataset(n_train=120, n_oot=120, seed=17)
    data_path = tmp_path / "tiny.parquet"
    raw.to_parquet(data_path, index=False)

    cases = (
        CpuBenchCase("tiny_tabicl_2t", "tiny", data_path, "tabicl", 2, "none", None),
        CpuBenchCase("tiny_lgbm_2t", "tiny", data_path, "lgbm", 2, "-", None),
    )
    out = run_cpu_benchmark(
        cases=cases,
        output_dir=tmp_path / "cpu_out",
        n_estimators=2,
        batch_size=1,
        score_chunk_size=100,
        seed=17,
        allow_auto_download=False,
    )

    summary_csv = out["artifacts"]["summary_csv"]
    report_md = out["artifacts"]["report_md"]
    assert summary_csv.exists()
    assert report_md.exists()

    df = pd.read_csv(summary_csv).set_index("name")
    assert len(df) == 2
    for col in ("peak_rss_mb", "oot_rows_per_sec", "fit_s", "predict_s", "total_s", "auc"):
        assert np.isfinite(df[col]).all()
    assert (df["peak_rss_mb"] > 0).all()
    assert (df["oot_rows_per_sec"] > 0).all()
    assert (df["fit_s"] >= 0).all()
    assert (df["predict_s"] >= 0).all()
    assert ((df["auc"] >= 0.0) & (df["auc"] <= 1.0)).all()
    assert float(df.loc["tiny_lgbm_2t", "peak_rss_mb"]) < float(df.loc["tiny_tabicl_2t", "peak_rss_mb"])
    assert "Pure-CPU Benchmark" in report_md.read_text(encoding="utf-8")
