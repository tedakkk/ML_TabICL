"""Multi-scale synthetic sample data generation and TabICLv2 vs LightGBM benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from ..common.data import generate_card_fee_dataset
from .pipeline import run_oot_experiment


@dataclass(frozen=True)
class ScaleSpec:
    """Dataset size tier for multi-order-of-magnitude model comparison."""

    name: str
    order_label: str
    n_train: int
    n_oot: int
    filename: str


DEFAULT_SCALE_SPECS: tuple[ScaleSpec, ...] = (
    ScaleSpec("500", "10^2", 250, 250, "card_fee_500.csv"),
    ScaleSpec("5k", "10^3", 2_500, 2_500, "card_fee_5k.parquet"),
    ScaleSpec("20k", "10^4", 10_000, 10_000, "card_fee_20k.parquet"),
    ScaleSpec("100k", "10^5", 50_000, 50_000, "card_fee_100k.parquet"),
)


def _write_dataset(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported sample dataset extension for {path}. Expected .csv or .parquet.")


def generate_sample_datasets(
    sample_dir: Path | str = Path("sample_data"),
    scales: Sequence[ScaleSpec] = DEFAULT_SCALE_SPECS,
    *,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Persist synthetic train+OOT cohorts across orders of magnitude."""
    target_dir = Path(sample_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for spec in scales:
        out_path = target_dir / spec.filename
        if overwrite or not out_path.exists():
            df = generate_card_fee_dataset(n_train=spec.n_train, n_oot=spec.n_oot, seed=seed)
            _write_dataset(df, out_path)
        files[spec.name] = out_path
    return files


def format_scale_comparison_report(summary_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    """Format multi-scale TabICLv2 vs LightGBM results into four Markdown tables."""
    lines = [
        "# TabICLv2 vs LightGBM Multi-Scale Comparison (2025 OOT)",
        "",
        f"Config: device=`{meta['device']}`, n_estimators=`{meta['n_estimators']}`, "
        f"batch_size=`{meta['batch_size']}`, kv_cache=`{meta['kv_cache']}`, "
        f"score_chunk_size=`{meta['score_chunk_size']}`, "
        f"tabicl_max_train_rows=`{meta['tabicl_max_train_rows']}`, seed=`{meta['seed']}`.",
        "",
        "## 1. Dataset & Context Summary",
        "",
        "| Scale | Order | Raw Rows | Train Eligible | TabICLv2 Train Used | LightGBM Train Used | OOT Scored | Base Rate |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['scale']} | {r['order']} | {int(r['raw_rows']):,} | {int(r['train_eligible']):,} | "
            f"{int(r['tabicl_train_used']):,} | {int(r['lgbm_train_used']):,} | "
            f"{int(r['oot_scored']):,} | {r['base_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## 2. Probability Ranking Quality (TabICLv2 vs LightGBM)",
            "",
            "| Scale | TabICLv2 AUC | LightGBM AUC | ΔAUC | TabICLv2 Gini | LightGBM Gini | TabICLv2 KS | LightGBM KS | ΔKS | TabICLv2 D10 Lift | LightGBM D10 Lift | Inv (T/L) | Gates (T/L) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['scale']} | {r['tabicl_auc']:.3f} | {r['lgbm_auc']:.3f} | {r['delta_auc']:+.3f} | "
            f"{r['tabicl_gini']:.3f} | {r['lgbm_gini']:.3f} | {r['tabicl_ks']:.1%} | {r['lgbm_ks']:.1%} | "
            f"{r['delta_ks']:+.1%} | {r['tabicl_d10_card_lift']:.2f}x | {r['lgbm_d10_card_lift']:.2f}x | "
            f"{int(r['tabicl_inversions'])}/{int(r['lgbm_inversions'])} | {r['tabicl_gates']}/{r['lgbm_gates']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Expected AF Revenue Lift & Prediction Agreement",
            "",
            "| Scale | TabICLv2 ExpAF D10 | LightGBM ExpAF D10 | TabICLv2 ExpAF Top30 | LightGBM ExpAF Top30 | TabICLv2 Brier | LightGBM Brier | Mean \\|Δp\\| | Spearman ρ | Top-10% Overlap |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['scale']} | {r['tabicl_exp_af_d10_af_lift']:.2f}x | {r['lgbm_exp_af_d10_af_lift']:.2f}x | "
            f"{r['tabicl_exp_af_top30_af_lift']:.2f}x | {r['lgbm_exp_af_top30_af_lift']:.2f}x | "
            f"{r['tabicl_brier']:.4f} | {r['lgbm_brier']:.4f} | {r['mean_abs_diff']:.4f} | "
            f"{r['spearman_rho']:.3f} | {r['top10_overlap']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 4. Fit & Predict Latency Scaling",
            "",
            "| Scale | TabICLv2 Fit (s) | TabICLv2 Predict (s) | TabICLv2 Total (s) | LightGBM Fit (s) | LightGBM Predict (s) | LightGBM Total (s) | Latency Ratio (T/L) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['scale']} | {r['tabicl_fit_s']:.2f} | {r['tabicl_predict_s']:.2f} | "
            f"{r['tabicl_total_s']:.2f} | {r['lgbm_fit_s']:.3f} | {r['lgbm_predict_s']:.3f} | "
            f"{r['lgbm_total_s']:.3f} | {r['latency_ratio']:.1f}x |"
        )

    return "\n".join(lines) + "\n"


def run_scale_comparison(
    sample_dir: Path | str = Path("sample_data"),
    output_dir: Path | str = Path("artifacts/scale_comparison"),
    scales: Sequence[ScaleSpec] = DEFAULT_SCALE_SPECS,
    *,
    seed: int = 42,
    device: str | None = None,
    n_estimators: int = 4,
    batch_size: int = 2,
    kv_cache: bool | str = "auto",
    n_jobs: int | None = None,
    score_chunk_size: int = 2000,
    tabicl_max_train_rows: int | None = 10_000,
    model_path: Path | str | None = None,
    allow_auto_download: bool = True,
    overwrite_samples: bool = False,
) -> dict[str, Any]:
    """Generate sample datasets if missing and compare TabICLv2 vs LightGBM across scales."""
    sample_files = generate_sample_datasets(
        sample_dir=sample_dir,
        scales=scales,
        seed=seed,
        overwrite=overwrite_samples,
    )
    effective_max_train = (
        tabicl_max_train_rows if (tabicl_max_train_rows is not None and tabicl_max_train_rows > 0) else None
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    per_scale: dict[str, dict[str, Any]] = {}
    resolved_device = device or "auto"

    for spec in scales:
        sample_path = sample_files[spec.name]
        res = run_oot_experiment(
            input_path=sample_path,
            device=device,
            n_estimators=n_estimators,
            batch_size=batch_size,
            kv_cache=kv_cache,
            n_jobs=n_jobs,
            model_path=model_path,
            allow_auto_download=allow_auto_download,
            score_chunk_size=score_chunk_size,
            max_train_rows=effective_max_train,
            skip_baseline=False,
            scored_format="csv",
            full_scored=False,
            seed=seed,
            output_dir=out_path / spec.name,
        )
        per_scale[spec.name] = res
        resolved_device = res["runtime"]["device"]

        by_name = {item["name"]: item for item in res["results"]}
        tab_prob = by_name["TabICLv2 (Prob)"]
        tab_exp = by_name["TabICLv2 (Expected AF)"]
        lgb_prob = by_name["LightGBM (Prob)"]
        lgb_exp = by_name["LightGBM (Expected AF)"]
        cmp = res["prediction_comparison"]
        if cmp is None:
            raise RuntimeError(f"Expected LightGBM prediction comparison for scale {spec.name!r}.")

        t = res["timings"]
        tab_total = t["tabicl_fit_s"] + t["tabicl_predict_s"]
        lgb_total = t["lgbm_total_s"]
        pool = res["pool_stats"]
        rt = res["runtime"]

        rows.append(
            {
                "scale": spec.name,
                "order": spec.order_label,
                "raw_rows": pool["raw_rows"],
                "train_eligible": pool["train_kept"],
                "tabicl_train_used": rt["train_used"],
                "lgbm_train_used": rt["baseline_train_used"],
                "oot_scored": rt["oot_scored"],
                "base_rate": tab_prob["base_rate"],
                "tabicl_auc": tab_prob["auc"],
                "lgbm_auc": lgb_prob["auc"],
                "delta_auc": tab_prob["auc"] - lgb_prob["auc"],
                "tabicl_gini": tab_prob["gini"],
                "lgbm_gini": lgb_prob["gini"],
                "tabicl_ks": tab_prob["ks"],
                "lgbm_ks": lgb_prob["ks"],
                "delta_ks": tab_prob["ks"] - lgb_prob["ks"],
                "tabicl_d10_card_lift": tab_prob["top10_lift"],
                "lgbm_d10_card_lift": lgb_prob["top10_lift"],
                "tabicl_d10_af_lift": tab_prob["top10_af_lift"],
                "lgbm_d10_af_lift": lgb_prob["top10_af_lift"],
                "tabicl_inversions": tab_prob["inversions"],
                "lgbm_inversions": lgb_prob["inversions"],
                "tabicl_gates": "PASS" if tab_prob["gates_passed"] else "FAIL",
                "lgbm_gates": "PASS" if lgb_prob["gates_passed"] else "FAIL",
                "tabicl_exp_af_d10_af_lift": tab_exp["top10_af_lift"],
                "lgbm_exp_af_d10_af_lift": lgb_exp["top10_af_lift"],
                "tabicl_exp_af_top30_af_lift": tab_exp["high_af_lift"],
                "lgbm_exp_af_top30_af_lift": lgb_exp["high_af_lift"],
                "tabicl_brier": cmp["tabicl_brier"],
                "lgbm_brier": cmp["lgbm_brier"],
                "mean_abs_diff": cmp["mean_abs_diff"],
                "pearson_r": cmp["pearson_r"],
                "spearman_rho": cmp["spearman_rho"],
                "top10_overlap": cmp["top10_overlap"],
                "tabicl_fit_s": t["tabicl_fit_s"],
                "tabicl_predict_s": t["tabicl_predict_s"],
                "tabicl_total_s": tab_total,
                "lgbm_fit_s": t["lgbm_fit_s"],
                "lgbm_predict_s": t["lgbm_predict_s"],
                "lgbm_total_s": lgb_total,
                "latency_ratio": tab_total / max(lgb_total, 1e-6),
            }
        )

    summary_df = pd.DataFrame(rows)
    meta = {
        "device": resolved_device,
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "kv_cache": kv_cache,
        "score_chunk_size": score_chunk_size,
        "tabicl_max_train_rows": effective_max_train if effective_max_train is not None else "uncapped",
        "seed": seed,
    }
    report_md = format_scale_comparison_report(summary_df, meta)

    summary_csv = out_path / "scale_comparison_summary.csv"
    report_path = out_path / "scale_comparison_report.md"
    summary_df.to_csv(summary_csv, index=False)
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "summary_df": summary_df,
        "report_md": report_md,
        "sample_files": sample_files,
        "artifacts": {
            "summary_csv": summary_csv,
            "report_md": report_path,
        },
        "per_scale": per_scale,
    }
