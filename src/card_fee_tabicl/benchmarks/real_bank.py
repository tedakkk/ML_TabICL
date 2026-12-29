"""Real-world banking benchmark using UCI Bank Marketing (bank-additional-full.csv)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .real_eval import evaluate_real_regime, train_label_and_order
from ..common.runtime import configure_cpu_threads, stratified_subsample

UCI_BANK_MARKETING_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
UCI_BANK_INNER_ZIP = "bank-additional.zip"
UCI_BANK_INNER_CSV = "bank-additional/bank-additional-full.csv"

REAL_BANK_CATEGORICAL_COLS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
REAL_BANK_NUMERIC_COLS = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
# Excludes `duration` (call length is only known after the call — post-outcome leakage per UCI docs).
REAL_BANK_FEATURE_COLS = REAL_BANK_CATEGORICAL_COLS + REAL_BANK_NUMERIC_COLS
REAL_BANK_TARGET_COL = "y_subscribed"
DEFAULT_REAL_BANK_TRAIN_SIZES: tuple[int | None, ...] = (400, 4_000, 10_000, None)


def download_uci_bank_marketing(
    dest_path: Path | str = Path("sample_data/uci_bank_marketing.parquet"),
    *,
    overwrite: bool = False,
    url: str = UCI_BANK_MARKETING_URL,
) -> Path:
    """Download UCI #222 bank-additional-full.csv (41,188 rows) and save leak-free Parquet."""
    out_path = Path(dest_path)
    if out_path.exists() and not overwrite:
        return out_path

    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        outer_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer_zf:
        inner_bytes = outer_zf.read(UCI_BANK_INNER_ZIP)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zf:
        raw_df = pd.read_csv(io.BytesIO(inner_zf.read(UCI_BANK_INNER_CSV)), sep=";")

    if "duration" in raw_df.columns:
        raw_df = raw_df.drop(columns=["duration"])
    if "y" not in raw_df.columns:
        raise ValueError("Downloaded UCI Bank Marketing CSV is missing target column 'y'.")

    df = raw_df.copy()
    df["row_order"] = np.arange(len(df), dtype=np.int32)
    df[REAL_BANK_TARGET_COL] = (df.pop("y").astype(str).str.strip().str.lower() == "yes").astype(np.int8)

    df["pdays"] = pd.to_numeric(df["pdays"], errors="coerce").replace(999, np.nan)
    for col in REAL_BANK_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    for col in REAL_BANK_CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].astype(str))

    ordered_cols = ["row_order"] + REAL_BANK_FEATURE_COLS + [REAL_BANK_TARGET_COL]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[ordered_cols].to_parquet(out_path, index=False)
    return out_path


def load_uci_bank_marketing(
    path: Path | str = Path("sample_data/uci_bank_marketing.parquet"),
    *,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load persisted UCI Bank Marketing Parquet, stripping leakage columns and normalizing dtypes."""
    data_path = Path(path)
    if not data_path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Real banking dataset not found: {data_path}")
        download_uci_bank_marketing(data_path)

    df = pd.read_parquet(data_path).copy()
    if "duration" in df.columns:
        df = df.drop(columns=["duration"])

    required = REAL_BANK_FEATURE_COLS + [REAL_BANK_TARGET_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"UCI Bank Marketing dataset is missing required columns: {missing}")

    if "row_order" not in df.columns:
        df["row_order"] = np.arange(len(df), dtype=np.int32)

    df["pdays"] = pd.to_numeric(df["pdays"], errors="coerce").replace(999, np.nan)
    for col in REAL_BANK_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    for col in REAL_BANK_CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].where(df[col].isna(), df[col].astype(str)))
    df[REAL_BANK_TARGET_COL] = pd.to_numeric(df[REAL_BANK_TARGET_COL], errors="raise").astype(np.int8)

    return df[["row_order"] + REAL_BANK_FEATURE_COLS + [REAL_BANK_TARGET_COL]]


def format_real_bank_report(summary_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    """Format 4-way real UCI Bank Marketing benchmark results into Markdown tables."""
    lines = [
        "# Real Banking Benchmark — UCI Bank Marketing (4-Way Comparison)",
        "",
        f"Source: UCI #222 `bank-additional-full.csv` ({meta['total_rows']:,} real Portuguese retail bank rows, May 2008 – Nov 2010).",
        "Leakage hygiene: `duration` dropped (post-call leakage); `pdays == 999` mapped to `NaN`; native categoricals preserved.",
        "Models: `TabICLv2` (context capped), `LGBM-Def` (fixed defaults), `LGBM-Tuned` (early stopping + reg grid; temporal tail on OOT, 3-fold stratified CV on i.i.d.), `Blend 50/50` (`0.5 TabICLv2 + 0.5 LGBM-Tuned`).",
        f"Config: device=`{meta['device']}`, n_estimators=`{meta['n_estimators']}`, "
        f"batch_size=`{meta['batch_size']}`, kv_cache=`{meta['kv_cache']}`, "
        f"score_chunk_size=`{meta['score_chunk_size']}`, "
        f"tabicl_max_train_rows=`{meta['tabicl_max_train_rows']}`, seed=`{meta['seed']}`.",
        "",
        "## 1. Regime & Context Summary",
        "",
        "| Regime | Split Mode | Scale | Train Available | TabICLv2 Used | LGBM Used | Test Rows | Train Pos % | Test Pos % | Tuned Best Iter |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | {r['split_mode']} | {r['order']} | {int(r['train_available']):,} | "
            f"{int(r['tabicl_train_used']):,} | {int(r['lgbm_train_used']):,} | {int(r['test_rows']):,} | "
            f"{r['train_pos_rate']:.2%} | {r['test_pos_rate']:.2%} | {int(r['lgbm_tuned_best_iter'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. 4-Way Probability Ranking Quality",
            "",
            "| Regime | TabICLv2 AUC | LGBM-Def AUC | LGBM-Tuned AUC | Blend AUC | Δ(T-Tuned) | Blend Gain | KS (T / Def / Tuned / B) | D10 Lift (T / Def / Tuned / B) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | {r['tabicl_auc']:.3f} | {r['lgbm_auc']:.3f} | "
            f"{r['lgbm_tuned_auc']:.3f} | {r['blend_auc']:.3f} | "
            f"{r['delta_auc_vs_tuned']:+.3f} | {r['blend_gain_auc']:+.3f} | "
            f"{r['tabicl_ks']:.1%} / {r['lgbm_ks']:.1%} / {r['lgbm_tuned_ks']:.1%} / {r['blend_ks']:.1%} | "
            f"{r['tabicl_d10_lift']:.2f}x / {r['lgbm_d10_lift']:.2f}x / {r['lgbm_tuned_d10_lift']:.2f}x / {r['blend_d10_lift']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 3. Calibration & Agreement (TabICLv2 vs LGBM-Tuned)",
            "",
            "| Regime | TabICLv2 Brier | LGBM-Def Brier | LGBM-Tuned Brier | Blend Brier | Mean \\|Δp\\| (T-Tuned) | Spearman ρ | Top-10% Overlap |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | {r['tabicl_brier']:.4f} | {r['lgbm_brier']:.4f} | "
            f"{r['lgbm_tuned_brier']:.4f} | {r['blend_brier']:.4f} | "
            f"{r['tuned_mean_abs_diff']:.4f} | {r['tuned_spearman_rho']:.3f} | "
            f"{r['tuned_top10_overlap']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 4. Fit & Predict Latency Scaling",
            "",
            "| Regime | TabICLv2 Total (s) | LGBM-Def Total (s) | LGBM-Tuned Total (s) | LGBM-Tuned Refit (s) | LGBM-Tuned Pred (s) | Ratio (T/Def) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | {r['tabicl_total_s']:.2f} | {r['lgbm_total_s']:.3f} | "
            f"{r['lgbm_tuned_total_s']:.3f} | {r['lgbm_tuned_refit_s']:.3f} | "
            f"{r['lgbm_tuned_predict_s']:.3f} | {r['latency_ratio']:.1f}x |"
        )

    return "\n".join(lines) + "\n"


def run_real_bank_benchmark(
    data_path: Path | str = Path("sample_data/uci_bank_marketing.parquet"),
    output_dir: Path | str = Path("artifacts/real_bank"),
    *,
    train_sizes: Sequence[int | None] = DEFAULT_REAL_BANK_TRAIN_SIZES,
    test_fraction: float = 0.2,
    include_chrono_oot: bool = True,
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
    auto_download_data: bool = True,
) -> dict[str, Any]:
    """Compare TabICLv2, LGBM-Default, LGBM-Tuned, and Blend 50/50 on UCI Bank Marketing."""
    threads = configure_cpu_threads(n_jobs)
    df = load_uci_bank_marketing(data_path, auto_download=auto_download_data)
    effective_max_train = (
        tabicl_max_train_rows if (tabicl_max_train_rows is not None and tabicl_max_train_rows > 0) else None
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    strat_train, strat_test = train_test_split(
        df,
        test_size=test_fraction,
        stratify=df[REAL_BANK_TARGET_COL],
        random_state=seed,
    )
    strat_train = strat_train.reset_index(drop=True)
    strat_test = strat_test.reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    per_regime: dict[str, dict[str, Any]] = {}
    resolved_device = device or "auto"
    largest_strat_key: str | None = None
    largest_strat_size = -1

    for size in train_sizes:
        sub_train = stratified_subsample(strat_train, REAL_BANK_TARGET_COL, size, seed=seed)
        label, order = train_label_and_order(size, len(strat_train))
        res = evaluate_real_regime(
            regime=label,
            split_mode="stratified_holdout",
            order_label=order,
            train_df=sub_train,
            test_df=strat_test,
            feature_cols=REAL_BANK_FEATURE_COLS,
            target_col=REAL_BANK_TARGET_COL,
            temporal_val=False,
            seed=seed,
            device=device,
            n_estimators=n_estimators,
            batch_size=batch_size,
            kv_cache=kv_cache,
            threads=threads,
            score_chunk_size=score_chunk_size,
            tabicl_max_train_rows=effective_max_train,
            model_path=model_path,
            allow_auto_download=allow_auto_download,
        )
        rows.append(res["row"])
        per_regime[label] = res
        resolved_device = res["device"]
        if len(sub_train) > largest_strat_size:
            largest_strat_size = len(sub_train)
            largest_strat_key = label

    if include_chrono_oot:
        chrono_df = df.sort_values("row_order").reset_index(drop=True)
        cut = int(len(chrono_df) * (1.0 - test_fraction))
        oot_train = chrono_df.iloc[:cut].reset_index(drop=True)
        oot_test = chrono_df.iloc[cut:].reset_index(drop=True)
        oot_res = evaluate_real_regime(
            regime="chrono_oot",
            split_mode="chronological_oot",
            order_label="OOT (2010)",
            train_df=oot_train,
            test_df=oot_test,
            feature_cols=REAL_BANK_FEATURE_COLS,
            target_col=REAL_BANK_TARGET_COL,
            temporal_val=True,
            seed=seed,
            device=device,
            n_estimators=n_estimators,
            batch_size=batch_size,
            kv_cache=kv_cache,
            threads=threads,
            score_chunk_size=score_chunk_size,
            tabicl_max_train_rows=effective_max_train,
            model_path=model_path,
            allow_auto_download=allow_auto_download,
        )
        rows.append(oot_res["row"])
        per_regime["chrono_oot"] = oot_res
        resolved_device = oot_res["device"]

        for key, res_key in (
            ("tabicl_oot_deciles", "tabicl_res"),
            ("lgbm_oot_deciles", "lgbm_res"),
            ("lgbm_tuned_oot_deciles", "lgbm_tuned_res"),
            ("blend_oot_deciles", "blend_res"),
        ):
            p = out_path / f"{key}.csv"
            oot_res[res_key]["decile_df"].to_csv(p, index=False)
            artifacts[key] = p

    if largest_strat_key is not None:
        largest = per_regime[largest_strat_key]
        for key, res_key in (
            ("tabicl_full_deciles", "tabicl_res"),
            ("lgbm_full_deciles", "lgbm_res"),
            ("lgbm_tuned_full_deciles", "lgbm_tuned_res"),
            ("blend_full_deciles", "blend_res"),
        ):
            p = out_path / f"{key}.csv"
            largest[res_key]["decile_df"].to_csv(p, index=False)
            artifacts[key] = p

        scored = largest["test_df"][["row_order", REAL_BANK_TARGET_COL]].head(200).copy()
        scored["p_tabicl"] = largest["p_tabicl"][:200]
        scored["p_lgbm"] = largest["p_lgbm"][:200]
        scored["p_lgbm_tuned"] = largest["p_lgbm_tuned"][:200]
        scored["p_blend"] = largest["p_blend"][:200]
        scored["p_diff_tabicl_minus_lgbm"] = scored["p_tabicl"] - scored["p_lgbm"]
        scored_path = out_path / "full_scored_sample.csv"
        scored.to_csv(scored_path, index=False)
        artifacts["full_scored_sample"] = scored_path

    summary_df = pd.DataFrame(rows)
    meta = {
        "total_rows": len(df),
        "device": resolved_device,
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "kv_cache": kv_cache,
        "score_chunk_size": score_chunk_size,
        "tabicl_max_train_rows": effective_max_train if effective_max_train is not None else "uncapped",
        "seed": seed,
    }
    report_md = format_real_bank_report(summary_df, meta)

    summary_csv = out_path / "real_bank_summary.csv"
    report_path = out_path / "real_bank_report.md"
    summary_df.to_csv(summary_csv, index=False)
    report_path.write_text(report_md, encoding="utf-8")
    artifacts["summary_csv"] = summary_csv
    artifacts["report_md"] = report_path

    return {
        "summary_df": summary_df,
        "report_md": report_md,
        "data_path": Path(data_path),
        "artifacts": artifacts,
        "per_regime": per_regime,
    }
