"""Focused tests for CML CPU runtime helpers, Parquet/CSV loading, and model reload."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from card_fee_tabicl import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    detect_container_cpus,
    generate_card_fee_dataset,
    load_card_fee_dataset,
    resolve_kv_cache_mode,
    resolve_tabicl_model_path,
    run_oot_experiment,
    stratified_subsample,
)


def test_detect_container_cpus_precedence(tmp_path: Path) -> None:
    v2_file = tmp_path / "cpu.max"
    v1_dir = tmp_path / "cpu_v1"
    v1_dir.mkdir()
    v2_file.write_text("400000 100000\n", encoding="utf-8")
    (v1_dir / "cpu.cfs_quota_us").write_text("200000\n", encoding="utf-8")
    (v1_dir / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")

    # CDSW_CPU_CORES wins over cgroup v2 and v1.
    assert detect_container_cpus(
        env={"CDSW_CPU_CORES": "6.0"},
        cgroup_v2_cpu_max=v2_file,
        cgroup_v1_dir=v1_dir,
    ) == 6

    # cgroup v2 finite quota wins over cgroup v1.
    assert detect_container_cpus(
        env={},
        cgroup_v2_cpu_max=v2_file,
        cgroup_v1_dir=v1_dir,
    ) == 4

    # cgroup v2 "max" falls through to cgroup v1.
    v2_file.write_text("max 100000\n", encoding="utf-8")
    assert detect_container_cpus(
        env={},
        cgroup_v2_cpu_max=v2_file,
        cgroup_v1_dir=v1_dir,
    ) == 2


def test_resolve_kv_cache_mode() -> None:
    assert (
        resolve_kv_cache_mode("auto", n_train_rows=2000, n_oot_rows=1000, score_chunk_size=2000, will_save_model=False)
        is False
    )
    assert (
        resolve_kv_cache_mode("auto", n_train_rows=2000, n_oot_rows=5000, score_chunk_size=2000, will_save_model=False)
        == "kv"
    )
    assert (
        resolve_kv_cache_mode("auto", n_train_rows=15000, n_oot_rows=5000, score_chunk_size=2000, will_save_model=False)
        == "repr"
    )
    assert (
        resolve_kv_cache_mode("auto", n_train_rows=2000, n_oot_rows=500, score_chunk_size=2000, will_save_model=True)
        == "kv"
    )
    assert (
        resolve_kv_cache_mode("none", n_train_rows=2000, n_oot_rows=5000, score_chunk_size=2000, will_save_model=True)
        is False
    )
    assert (
        resolve_kv_cache_mode("repr", n_train_rows=500, n_oot_rows=500, score_chunk_size=0, will_save_model=False)
        == "repr"
    )
    assert (
        resolve_kv_cache_mode("kv", n_train_rows=500, n_oot_rows=500, score_chunk_size=0, will_save_model=False)
        == "kv"
    )
    with pytest.raises(ValueError):
        resolve_kv_cache_mode("bogus", n_train_rows=100, n_oot_rows=100, score_chunk_size=0, will_save_model=False)


def test_stratified_subsample() -> None:
    raw = generate_card_fee_dataset(n_train=600, n_oot=100, seed=5)
    tr = raw[raw["split"] == "train"].reset_index(drop=True)
    orig_rate = float(tr["y_pay_and_retain"].mean())

    capped = stratified_subsample(tr, "y_pay_and_retain", max_rows=200, seed=5)
    assert len(capped) == 200
    assert float(capped["y_pay_and_retain"].mean()) == pytest.approx(orig_rate, abs=0.02)

    unchanged = stratified_subsample(tr, "y_pay_and_retain", max_rows=10_000, seed=5)
    assert len(unchanged) == len(tr)


def test_load_card_fee_dataset_parquet_and_csv_variants(tmp_path: Path) -> None:
    raw = generate_card_fee_dataset(n_train=120, n_oot=80, seed=11)

    # Single CSV with string auto_waiver_eligible and dropped realized_af_hkd.
    csv_df = raw.drop(columns=["realized_af_hkd"]).copy()
    csv_df["auto_waiver_eligible"] = csv_df["auto_waiver_eligible"].map({True: "true", False: "false"})
    csv_file = tmp_path / "single.csv"
    csv_df.to_csv(csv_file, index=False)
    loaded_csv = load_card_fee_dataset(csv_file)
    assert len(loaded_csv) == len(raw)
    assert loaded_csv["auto_waiver_eligible"].dtype == bool
    assert int(loaded_csv["auto_waiver_eligible"].sum()) == int(raw["auto_waiver_eligible"].sum())
    assert "realized_af_hkd" in loaded_csv.columns
    for col in CATEGORICAL_COLS:
        assert str(loaded_csv[col].dtype) == "category"

    # Single Parquet with unseen custom card_tier and missing auto_waiver_eligible.
    pq_df = raw.drop(columns=["auto_waiver_eligible"]).copy()
    pq_df["card_tier"] = pq_df["card_tier"].astype(str)
    pq_df.loc[0, "card_tier"] = "WorldElite"
    pq_file = tmp_path / "single.parquet"
    pq_df.to_parquet(pq_file, index=False)
    loaded_pq = load_card_fee_dataset(pq_file)
    assert loaded_pq["card_tier"].notna().all()
    assert "WorldElite" in set(loaded_pq["card_tier"].cat.categories)
    assert (~loaded_pq["auto_waiver_eligible"]).all()

    # Multi-part Parquet directory (PySpark style).
    pq_dir = tmp_path / "spark_pq"
    pq_dir.mkdir()
    raw.iloc[:100].to_parquet(pq_dir / "part-00000.parquet", index=False)
    raw.iloc[100:].to_parquet(pq_dir / "part-00001.parquet", index=False)
    loaded_pq_dir = load_card_fee_dataset(pq_dir)
    assert len(loaded_pq_dir) == len(raw)

    # Multi-part CSV directory (PySpark style).
    csv_dir = tmp_path / "spark_csv"
    csv_dir.mkdir()
    raw.iloc[:100].to_csv(csv_dir / "part-00000.csv", index=False)
    raw.iloc[100:].to_csv(csv_dir / "part-00001.csv", index=False)
    loaded_csv_dir = load_card_fee_dataset(csv_dir)
    assert len(loaded_csv_dir) == len(raw)

    # Missing required feature raises ValueError.
    bad_file = tmp_path / "bad.csv"
    raw.drop(columns=[FEATURE_COLS[0]]).to_csv(bad_file, index=False)
    with pytest.raises(ValueError, match="missing required feature columns"):
        load_card_fee_dataset(bad_file)


def test_cpu_pipeline_parquet_save_and_reload_oot_only(tmp_path: Path) -> None:
    raw = generate_card_fee_dataset(n_train=300, n_oot=150, seed=19)
    in_parquet = tmp_path / "input.parquet"
    raw.to_parquet(in_parquet, index=False)

    model_file = tmp_path / "tabicl_cached.pkl"
    fit_out_dir = tmp_path / "fit_artifacts"
    fit_res = run_oot_experiment(
        input_path=in_parquet,
        device="cpu",
        n_estimators=2,
        batch_size=1,
        kv_cache="kv",
        score_chunk_size=30,
        max_train_rows=100,
        save_model_path=model_file,
        allow_auto_download=False,
        skip_baseline=True,
        scored_format="parquet",
        full_scored=True,
        output_dir=fit_out_dir,
        seed=19,
    )
    assert model_file.exists()
    assert fit_res["runtime"]["train_used"] == 100
    assert fit_res["runtime"]["kv_cache"] == "kv"
    assert fit_res["timings"]["hgb_total_s"] == 0.0
    assert "report" in fit_res["artifacts"]
    fit_scored = pd.read_parquet(fit_res["artifacts"]["oot_scored"])
    assert len(fit_scored) == fit_res["pool_stats"]["oot_kept"]
    assert "p_hgb" not in fit_scored.columns

    # Reload saved model on unlabeled OOT-only Parquet (no train rows, no target columns).
    oot_only = raw[raw["split"] == "oot"].drop(columns=["y_pay_and_retain", "realized_af_hkd"])
    oot_only_path = tmp_path / "oot_only.parquet"
    oot_only.to_parquet(oot_only_path, index=False)

    score_out_dir = tmp_path / "score_artifacts"
    reload_res = run_oot_experiment(
        input_path=oot_only_path,
        device="cpu",
        batch_size=1,
        score_chunk_size=30,
        load_model_path=model_file,
        allow_auto_download=False,
        skip_baseline=True,
        scored_format="parquet",
        full_scored=True,
        output_dir=score_out_dir,
        seed=19,
    )
    assert reload_res["results"] == []
    assert reload_res["report_md"] == ""
    reload_scored = pd.read_parquet(reload_res["artifacts"]["oot_scored"])
    assert len(reload_scored) == len(fit_scored)
    assert np.allclose(reload_scored["p_tabicl"].to_numpy(), fit_scored["p_tabicl"].to_numpy(), atol=1e-5)


def test_resolve_tabicl_model_path_precedence_and_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_name = "dummy.ckpt"
    raw = b"alpha-" * 100 + b"beta-" * 100 + b"gamma"
    expected_sha = hashlib.sha256(raw).hexdigest()
    expected_size = len(raw)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    p0 = models_dir / f"{ckpt_name}.part00"
    p1 = models_dir / f"{ckpt_name}.part01"
    p0.write_bytes(raw[:500])
    p1.write_bytes(raw[500:])

    # 1. Explicit model_path overrides env and bundled parts.
    explicit = tmp_path / "explicit.ckpt"
    monkeypatch.setenv("TABICL_MODEL_PATH", str(tmp_path / "from_env.ckpt"))
    assert resolve_tabicl_model_path(explicit, checkpoint_name=ckpt_name, search_dirs=[models_dir]) == explicit

    # 2. TABICL_MODEL_PATH overrides bundled parts.
    assert resolve_tabicl_model_path(None, checkpoint_name=ckpt_name, search_dirs=[models_dir]) == (
        tmp_path / "from_env.ckpt"
    )
    monkeypatch.delenv("TABICL_MODEL_PATH", raising=False)

    # 3. Reassembles split parts, validates SHA-256, caches merged file, and reuses it.
    assembled = resolve_tabicl_model_path(
        None,
        checkpoint_name=ckpt_name,
        search_dirs=[models_dir],
        expected_sha256=expected_sha,
        expected_size=expected_size,
    )
    assert assembled == models_dir / ckpt_name
    assert assembled.read_bytes() == raw
    assert list(models_dir.glob("*.tmp")) == []

    # Remove parts to prove subsequent lookup returns cached merged file directly.
    p0.unlink()
    p1.unlink()
    cached_again = resolve_tabicl_model_path(
        None,
        checkpoint_name=ckpt_name,
        search_dirs=[models_dir],
        expected_sha256=expected_sha,
        expected_size=expected_size,
    )
    assert cached_again == assembled

    # 4. Corrupted part raises ValueError and leaves no .ckpt or .tmp behind.
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir()
    (bad_dir / f"{ckpt_name}.part00").write_bytes(raw[:-1] + b"X")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_tabicl_model_path(
            None,
            checkpoint_name=ckpt_name,
            search_dirs=[bad_dir],
            expected_sha256=expected_sha,
            expected_size=expected_size,
        )
    assert not (bad_dir / ckpt_name).exists()
    assert list(bad_dir.glob("*.tmp")) == []

    # 5. Read-only models dir falls back cleanly to cache_dir.
    ro_dir = tmp_path / "ro_models"
    ro_dir.mkdir()
    (ro_dir / f"{ckpt_name}.part00").write_bytes(raw[:500])
    (ro_dir / f"{ckpt_name}.part01").write_bytes(raw[500:])
    fallback_cache = tmp_path / "fallback_cache"
    orig_mode = ro_dir.stat().st_mode
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        # Skip if running as root (chmod doesn't block writes for root).
        if not os.access(ro_dir, os.W_OK):
            ro_assembled = resolve_tabicl_model_path(
                None,
                checkpoint_name=ckpt_name,
                search_dirs=[ro_dir],
                expected_sha256=expected_sha,
                expected_size=expected_size,
                cache_dir=fallback_cache,
            )
            assert ro_assembled == fallback_cache / ckpt_name
            assert ro_assembled.read_bytes() == raw
    finally:
        ro_dir.chmod(orig_mode)

    # 6. Empty search_dirs returns None.
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    assert resolve_tabicl_model_path(None, checkpoint_name=ckpt_name, search_dirs=[empty_dir]) is None


def test_notebooks_valid_nbformat_and_python_syntax() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_dir = repo_root / "notebooks"
    expected = (
        "tabicl/01_train_tabicl.ipynb",
        "tabicl/02_predict_tabicl.ipynb",
        "lgbm/01_train_lgbm.ipynb",
        "lgbm/02_predict_lgbm.ipynb",
        "benchmarks/01_card_fee_samples.ipynb",
        "benchmarks/02_uci_bank_marketing.ipynb",
        "benchmarks/03_taiwan_credit_default.ipynb",
        "benchmarks/04_cml_cpu_profiling.ipynb",
    )
    for name in expected:
        path = nb_dir / name
        assert path.is_file(), f"Missing notebook: {path}"
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] >= 5
        assert nb["cells"]
        ids = [cell["id"] for cell in nb["cells"]]
        assert len(ids) == len(set(ids)), f"Duplicate cell ids in {name}"
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == []
                assert cell["execution_count"] is None
                ast.parse("".join(cell["source"]), filename=f"{name}:{cell['id']}")
