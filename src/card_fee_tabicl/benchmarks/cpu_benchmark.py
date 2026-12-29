"""Pure-CPU (Cloudera CML 4/8 vCPU simulation) latency, throughput & Peak RSS benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from ..tabicl_model.model_store import resolve_tabicl_model_path


@dataclass(frozen=True)
class CpuBenchCase:
    """Single isolated CPU benchmark run executed in its own Python process."""

    name: str
    dataset_label: str
    input_path: Path
    model: str  # "tabicl" | "lgbm"
    n_jobs: int
    kv_cache: str  # "kv" | "repr" | "none" | "-"
    max_train_rows: int | None = None


DEFAULT_CPU_CASES: tuple[CpuBenchCase, ...] = (
    CpuBenchCase("5k_tabicl_4t_kv", "5k", Path("sample_data/card_fee_5k.parquet"), "tabicl", 4, "kv", None),
    CpuBenchCase("5k_tabicl_4t_repr", "5k", Path("sample_data/card_fee_5k.parquet"), "tabicl", 4, "repr", None),
    CpuBenchCase("5k_tabicl_8t_kv", "5k", Path("sample_data/card_fee_5k.parquet"), "tabicl", 8, "kv", None),
    CpuBenchCase("5k_lgbm_4t", "5k", Path("sample_data/card_fee_5k.parquet"), "lgbm", 4, "-", None),
    CpuBenchCase("5k_lgbm_8t", "5k", Path("sample_data/card_fee_5k.parquet"), "lgbm", 8, "-", None),
    CpuBenchCase("20k_tabicl_4t_kv", "20k", Path("sample_data/card_fee_20k.parquet"), "tabicl", 4, "kv", 6000),
    CpuBenchCase("20k_tabicl_4t_repr", "20k", Path("sample_data/card_fee_20k.parquet"), "tabicl", 4, "repr", 6000),
    CpuBenchCase("20k_tabicl_8t_kv", "20k", Path("sample_data/card_fee_20k.parquet"), "tabicl", 8, "kv", 6000),
    CpuBenchCase("20k_lgbm_4t", "20k", Path("sample_data/card_fee_20k.parquet"), "lgbm", 4, "-", None),
    CpuBenchCase("20k_lgbm_8t", "20k", Path("sample_data/card_fee_20k.parquet"), "lgbm", 8, "-", None),
)


def _recommend_pod_ram_gb(peak_rss_mb: float) -> str:
    """Map peak RSS with 1.5x safety headroom onto standard Kubernetes/CML pod RAM tiers."""
    needed_mb = peak_rss_mb * 1.5
    if needed_mb <= 1024:
        return "2 GB"
    if needed_mb <= 2048:
        return "4 GB"
    if needed_mb <= 4096:
        return "8 GB"
    if needed_mb <= 16384:
        return "16 GB"
    return "32 GB+"


def format_cpu_benchmark_report(summary_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    """Render CML pure-CPU benchmark results and pod sizing takeaways as Markdown."""
    lines = [
        "# Pure-CPU Benchmark (Cloudera CML 4 / 8 vCPU Pod Simulation)",
        "",
        "Each case ran in an isolated Python process (`OMP/MKL/OPENBLAS/NUMEXPR` pinned before import) to record true OS high-water Peak RSS (`ru_maxrss`).",
        f"Config: device=`cpu`, n_estimators=`{meta['n_estimators']}`, batch_size=`{meta['batch_size']}`, "
        f"score_chunk_size=`{meta['score_chunk_size']}`, seed=`{meta['seed']}`.",
        "",
        "| Case | Dataset | Model | vCPU | KV Cache | Train Used | OOT Scored | Fit (s) | Predict (s) | Total (s) | OOT rows/s | Est. 100k OOT | Peak RSS (MB) | Pod RAM (1.5x) | AUC |",
        "| :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        est_txt = f"{r['est_100k_oot_min']:.2f} min" if r["est_100k_oot_min"] >= 0.1 else f"{r['est_100k_oot_min'] * 60:.1f} s"
        lines.append(
            f"| {r['name']} | {r['dataset']} | {r['model']} | {int(r['n_jobs'])} | {r['kv_cache']} | "
            f"{int(r['train_used']):,} | {int(r['oot_scored']):,} | {r['fit_s']:.2f} | {r['predict_s']:.2f} | "
            f"{r['total_s']:.2f} | {r['oot_rows_per_sec']:,.1f} | {est_txt} | {r['peak_rss_mb']:,.0f} | "
            f"{r['pod_ram_rec']} | {r['auc']:.3f} |"
        )

    lines.extend(["", "## Key CML Sizing Takeaways", ""])
    for ds in summary_df["dataset"].unique():
        sub = summary_df[summary_df["dataset"] == ds]
        t_4_kv = sub[(sub["model"] == "tabicl") & (sub["n_jobs"] == 4) & (sub["kv_cache"] == "kv")]
        t_4_repr = sub[(sub["model"] == "tabicl") & (sub["n_jobs"] == 4) & (sub["kv_cache"] == "repr")]
        t_8_kv = sub[(sub["model"] == "tabicl") & (sub["n_jobs"] == 8) & (sub["kv_cache"] == "kv")]
        l_4 = sub[(sub["model"] == "lgbm") & (sub["n_jobs"] == 4)]
        parts: list[str] = []
        if len(t_4_kv) and len(l_4):
            lat_ratio = float(t_4_kv["total_s"].iloc[0]) / max(float(l_4["total_s"].iloc[0]), 1e-6)
            rss_ratio = float(t_4_kv["peak_rss_mb"].iloc[0]) / max(float(l_4["peak_rss_mb"].iloc[0]), 1e-6)
            parts.append(f"TabICLv2(4T, kv) vs LightGBM(4T): **{lat_ratio:.1f}x** total latency, **{rss_ratio:.1f}x** Peak RSS")
        if len(t_4_kv) and len(t_4_repr):
            rss_saved = float(t_4_kv["peak_rss_mb"].iloc[0]) - float(t_4_repr["peak_rss_mb"].iloc[0])
            parts.append(f"`repr` vs `kv` at 4T: saved **{rss_saved:,.0f} MB** RSS, Δtotal **{float(t_4_repr['total_s'].iloc[0]) - float(t_4_kv['total_s'].iloc[0]):+.1f}s**")
        if len(t_4_kv) and len(t_8_kv):
            speedup = float(t_4_kv["total_s"].iloc[0]) / max(float(t_8_kv["total_s"].iloc[0]), 1e-6)
            parts.append(f"4→8 vCPU scaling (kv): **{speedup:.2f}x**")
        if parts:
            lines.append(f"- **{ds}**: " + "; ".join(parts) + ".")

    return "\n".join(lines) + "\n"


def run_cpu_benchmark(
    cases: Sequence[CpuBenchCase] = DEFAULT_CPU_CASES,
    output_dir: Path | str = Path("artifacts/cpu_benchmark"),
    *,
    n_estimators: int = 4,
    batch_size: int = 2,
    score_chunk_size: int = 2000,
    seed: int = 42,
    model_path: Path | str | None = None,
    allow_auto_download: bool = True,
) -> dict[str, Any]:
    """Execute isolated CPU benchmark cases and save summary CSV + Markdown report."""
    worker_script = Path(__file__).with_name("_cpu_bench_worker.py")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_model: Path | None = None
    if any(case.model.strip().lower() == "tabicl" for case in cases):
        resolved_model = resolve_tabicl_model_path(model_path)

    rows: list[dict[str, Any]] = []
    for case in cases:
        if not case.input_path.exists():
            raise FileNotFoundError(f"Benchmark input not found: {case.input_path}")
        max_rows_arg = str(case.max_train_rows if case.max_train_rows and case.max_train_rows > 0 else 0)
        worker_env: dict[str, str] | None = None
        if case.model.strip().lower() == "tabicl" and resolved_model is not None:
            worker_env = dict(os.environ)
            worker_env["TABICL_MODEL_PATH"] = str(resolved_model)
        proc = subprocess.run(
            [
                sys.executable,
                str(worker_script),
                case.model,
                str(case.input_path),
                str(case.n_jobs),
                case.kv_cache,
                max_rows_arg,
                str(score_chunk_size),
                str(n_estimators),
                str(batch_size),
                str(seed),
                "1" if allow_auto_download else "0",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=worker_env,
        )
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append(
            {
                "name": case.name,
                "dataset": case.dataset_label,
                "model": case.model,
                "n_jobs": case.n_jobs,
                "kv_cache": case.kv_cache,
                "max_train_rows": case.max_train_rows or 0,
                **metrics,
                "pod_ram_rec": _recommend_pod_ram_gb(float(metrics["peak_rss_mb"])),
            }
        )

    summary_df = pd.DataFrame(rows)
    meta = {
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "score_chunk_size": score_chunk_size,
        "seed": seed,
    }
    report_md = format_cpu_benchmark_report(summary_df, meta)

    summary_csv = out_path / "cpu_benchmark_summary.csv"
    report_path = out_path / "cpu_benchmark_report.md"
    summary_df.to_csv(summary_csv, index=False)
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "summary_df": summary_df,
        "report_md": report_md,
        "artifacts": {
            "summary_csv": summary_csv,
            "report_md": report_path,
        },
    }
