"""Real credit card benchmark using Taiwan Credit Card Default (UCI #350 / OpenML #42477)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from .real_eval import evaluate_real_regime, train_label_and_order
from ..common.runtime import configure_cpu_threads, stratified_subsample

OPENML_CREDIT_DEFAULT_ID = 42477

_OPENML_RENAME_MAP = {
    "x1": "limit_bal",
    "x2": "sex",
    "x3": "education",
    "x4": "marriage",
    "x5": "age",
    "x6": "pay_0",
    "x7": "pay_2",
    "x8": "pay_3",
    "x9": "pay_4",
    "x10": "pay_5",
    "x11": "pay_6",
    "x12": "bill_amt1",
    "x13": "bill_amt2",
    "x14": "bill_amt3",
    "x15": "bill_amt4",
    "x16": "bill_amt5",
    "x17": "bill_amt6",
    "x18": "pay_amt1",
    "x19": "pay_amt2",
    "x20": "pay_amt3",
    "x21": "pay_amt4",
    "x22": "pay_amt5",
    "x23": "pay_amt6",
    "y": "y_default",
}

CREDIT_DEFAULT_CATEGORICAL_COLS = ["sex", "education", "marriage"]
CREDIT_DEFAULT_NUMERIC_COLS = [
    "limit_bal",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]
CREDIT_DEFAULT_FEATURE_COLS = CREDIT_DEFAULT_CATEGORICAL_COLS + CREDIT_DEFAULT_NUMERIC_COLS
CREDIT_DEFAULT_TARGET_COL = "y_default"
CREDIT_DEFAULT_EXPOSURE_COL = "limit_bal"
DEFAULT_CREDIT_TRAIN_SIZES: tuple[int | None, ...] = (400, 4_000, 10_000, None)


def download_taiwan_credit_default(
    dest_path: Path | str = Path("sample_data/taiwan_credit_default.parquet"),
    *,
    overwrite: bool = False,
) -> Path:
    """Fetch OpenML #42477 (UCI #350 Taiwan Credit Card Default, 30,000 rows) and save Parquet."""
    out_path = Path(dest_path)
    if out_path.exists() and not overwrite:
        return out_path

    ds = fetch_openml(data_id=OPENML_CREDIT_DEFAULT_ID, as_frame=True, parser="auto")
    df = ds.frame.rename(columns=_OPENML_RENAME_MAP).copy()

    missing = [col for col in CREDIT_DEFAULT_FEATURE_COLS + [CREDIT_DEFAULT_TARGET_COL] if col not in df.columns]
    if missing:
        raise ValueError(f"Fetched Taiwan Credit Default dataset is missing columns: {missing}")

    for col in CREDIT_DEFAULT_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in CREDIT_DEFAULT_CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].astype(str))
    df[CREDIT_DEFAULT_TARGET_COL] = pd.to_numeric(df[CREDIT_DEFAULT_TARGET_COL], errors="raise").astype("int8")

    ordered_cols = CREDIT_DEFAULT_FEATURE_COLS + [CREDIT_DEFAULT_TARGET_COL]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[ordered_cols].to_parquet(out_path, index=False)
    return out_path


def load_taiwan_credit_default(
    path: Path | str = Path("sample_data/taiwan_credit_default.parquet"),
    *,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load persisted Taiwan Credit Card Default Parquet and normalize feature/target dtypes."""
    data_path = Path(path)
    if not data_path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Credit default dataset not found: {data_path}")
        download_taiwan_credit_default(data_path)

    df = pd.read_parquet(data_path).copy()
    required = CREDIT_DEFAULT_FEATURE_COLS + [CREDIT_DEFAULT_TARGET_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Taiwan Credit Default dataset is missing required columns: {missing}")

    for col in CREDIT_DEFAULT_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in CREDIT_DEFAULT_CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].where(df[col].isna(), df[col].astype(str)))
    df[CREDIT_DEFAULT_TARGET_COL] = pd.to_numeric(df[CREDIT_DEFAULT_TARGET_COL], errors="raise").astype("int8")

    return df[required]


def format_credit_default_report(summary_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    """Format 4-way Taiwan Credit Card Default benchmark results into Markdown tables."""
    lines = [
        "# Real Credit Card Benchmark — Taiwan Credit Card Default (4-Way Comparison)",
        "",
        f"Source: UCI #350 / OpenML #42477 ({meta['total_rows']:,} real Taiwan credit card accounts, 23 features including `limit_bal` + 6-month repayment/bill history).",
        "Models: `TabICLv2` (context capped), `LGBM-Def` (fixed defaults), `LGBM-Tuned` (3-fold stratified CV + early stopping + reg grid), `Blend 50/50` (`0.5 TabICLv2 + 0.5 LGBM-Tuned`).",
        f"Config: device=`{meta['device']}`, n_estimators=`{meta['n_estimators']}`, "
        f"batch_size=`{meta['batch_size']}`, kv_cache=`{meta['kv_cache']}`, "
        f"score_chunk_size=`{meta['score_chunk_size']}`, "
        f"tabicl_max_train_rows=`{meta['tabicl_max_train_rows']}`, seed=`{meta['seed']}`.",
        "",
        "## 1. Regime & Context Summary",
        "",
        "| Regime | Scale | Train Available | TabICLv2 Used | LGBM Used | Test Cards | Train Default % | Test Default % | Tuned Best Iter |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | {r['order']} | {int(r['train_available']):,} | "
            f"{int(r['tabicl_train_used']):,} | {int(r['lgbm_train_used']):,} | "
            f"{int(r['test_rows']):,} | {r['train_pos_rate']:.2%} | {r['test_pos_rate']:.2%} | "
            f"{int(r['lgbm_tuned_best_iter'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. 4-Way Default Probability Ranking Quality",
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
            "## 3. Exposure Lift (`limit_bal`) & Calibration",
            "",
            "| Regime | Prob D10 Exp Lift (T / Tuned / B) | ExpRisk (`p×limit_bal`) D10 Lift (T / Tuned / B) | Brier (T / Def / Tuned / B) | Mean \\|Δp\\| (T-Tuned) | Top-10% Overlap |",
            "| :--- | :---: | :---: | :---: | ---: | ---: |",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['regime']} | "
            f"{r['tabicl_d10_exp_lift']:.2f}x / {r['lgbm_tuned_d10_exp_lift']:.2f}x / {r['blend_d10_exp_lift']:.2f}x | "
            f"{r['tabicl_exp_risk_d10_lift']:.2f}x / {r['lgbm_tuned_exp_risk_d10_lift']:.2f}x / {r['blend_exp_risk_d10_lift']:.2f}x | "
            f"{r['tabicl_brier']:.4f} / {r['lgbm_brier']:.4f} / {r['lgbm_tuned_brier']:.4f} / {r['blend_brier']:.4f} | "
            f"{r['tuned_mean_abs_diff']:.4f} | {r['tuned_top10_overlap']:.1%} |"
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


def run_credit_default_benchmark(
    data_path: Path | str = Path("sample_data/taiwan_credit_default.parquet"),
    output_dir: Path | str = Path("artifacts/credit_default"),
    *,
    train_sizes: Sequence[int | None] = DEFAULT_CREDIT_TRAIN_SIZES,
    test_fraction: float = 0.2,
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
    """Compare TabICLv2, LGBM-Default, LGBM-Tuned, and Blend 50/50 on Taiwan Credit Card Default."""
    threads = configure_cpu_threads(n_jobs)
    df = load_taiwan_credit_default(data_path, auto_download=auto_download_data)
    effective_max_train = (
        tabicl_max_train_rows if (tabicl_max_train_rows is not None and tabicl_max_train_rows > 0) else None
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    strat_train, strat_test = train_test_split(
        df,
        test_size=test_fraction,
        stratify=df[CREDIT_DEFAULT_TARGET_COL],
        random_state=seed,
    )
    strat_train = strat_train.reset_index(drop=True)
    strat_test = strat_test.reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    per_regime: dict[str, dict[str, Any]] = {}
    resolved_device = device or "auto"
    largest_key: str | None = None
    largest_size = -1

    for size in train_sizes:
        sub_train = stratified_subsample(strat_train, CREDIT_DEFAULT_TARGET_COL, size, seed=seed)
        label, order = train_label_and_order(size, len(strat_train))
        res = evaluate_real_regime(
            regime=label,
            split_mode="stratified_holdout",
            order_label=order,
            train_df=sub_train,
            test_df=strat_test,
            feature_cols=CREDIT_DEFAULT_FEATURE_COLS,
            target_col=CREDIT_DEFAULT_TARGET_COL,
            exposure_col=CREDIT_DEFAULT_EXPOSURE_COL,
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
        if len(sub_train) > largest_size:
            largest_size = len(sub_train)
            largest_key = label

    if largest_key is not None:
        largest = per_regime[largest_key]
        for key, res_key in (
            ("tabicl_full_deciles", "tabicl_res"),
            ("lgbm_tuned_full_deciles", "lgbm_tuned_res"),
            ("blend_full_deciles", "blend_res"),
        ):
            p = out_path / f"{key}.csv"
            largest[res_key]["decile_df"].to_csv(p, index=False)
            artifacts[key] = p

        scored = largest["test_df"][[CREDIT_DEFAULT_EXPOSURE_COL, CREDIT_DEFAULT_TARGET_COL]].head(200).copy()
        scored["p_tabicl"] = largest["p_tabicl"][:200]
        scored["p_lgbm"] = largest["p_lgbm"][:200]
        scored["p_lgbm_tuned"] = largest["p_lgbm_tuned"][:200]
        scored["p_blend"] = largest["p_blend"][:200]
        exp_vals = pd.to_numeric(scored[CREDIT_DEFAULT_EXPOSURE_COL], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        scored["exp_risk_tabicl"] = scored["p_tabicl"] * exp_vals
        scored["exp_risk_lgbm_tuned"] = scored["p_lgbm_tuned"] * exp_vals
        scored["exp_risk_blend"] = scored["p_blend"] * exp_vals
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
    report_md = format_credit_default_report(summary_df, meta)

    summary_csv = out_path / "credit_default_summary.csv"
    report_path = out_path / "credit_default_report.md"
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
