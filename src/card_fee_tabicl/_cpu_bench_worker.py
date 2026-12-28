"""Standalone pure-CPU benchmark worker (zero card_fee_tabicl imports).

Invoked as a script path per benchmark case so each run gets:
1. OpenMP/BLAS thread env vars pinned BEFORE importing torch or lightgbm.
2. Honest per-process OS high-water Peak RSS (`ru_maxrss`).
3. Zero torch import during LightGBM runs (true RSS + macOS libomp safety).
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

FEATURE_COLS = [
    "card_tier",
    "card_type",
    "billed_af_hkd",
    "mob",
    "is_principal_card",
    "is_autopay",
    "prior_af_paid_cnt_3y",
    "prior_waiver_req_cnt_3y",
    "prior_waiver_success_rate",
    "days_bill_to_call_last_af",
    "card_share_of_wallet",
    "has_recurring_bind",
    "benefit_redemptions_12m",
    "credit_limit_hkd",
    "spend_12m_hkd",
    "credit_utilization",
    "spend_trend_3m_vs_12m",
    "af_to_spend_ratio",
    "total_aum_hkd",
    "af_to_aum_ratio",
    "app_bill_views_6m",
    "cs_inquiry_cnt_6m",
]
CATEGORICAL_COLS = ["card_tier", "card_type"]
TABICL_V2_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"


def _set_thread_env(n_jobs: int) -> None:
    val = str(max(1, int(n_jobs)))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = val


def _load_eligible_splits(path: Path):
    import numpy as np
    import pandas as pd

    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path).copy()
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path).copy()
    else:
        raise ValueError(f"Unsupported input format for {path}")

    if "auto_waiver_eligible" in df.columns:
        col = df["auto_waiver_eligible"]
        if pd.api.types.is_bool_dtype(col):
            mask = ~col.fillna(False).astype(bool)
        elif pd.api.types.is_numeric_dtype(col):
            mask = col.fillna(0).astype(float) == 0.0
        else:
            mask = ~col.fillna("").astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "t"})
        df = df.loc[mask].reset_index(drop=True)

    for col in CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].where(df[col].isna(), df[col].astype(str)))
    for col in FEATURE_COLS:
        if col in CATEGORICAL_COLS:
            continue
        if pd.api.types.is_float_dtype(df[col]) and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    oot_df = df[df["split"] == "oot"].reset_index(drop=True)
    return train_df, oot_df


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(raw) / (1024.0 * 1024.0)
    return float(raw) / 1024.0


def main(argv: list[str]) -> None:
    if len(argv) != 11:
        raise SystemExit(
            "Usage: _cpu_bench_worker.py <model> <input_path> <n_jobs> <kv_cache> "
            "<max_train_rows> <score_chunk_size> <n_estimators> <batch_size> <seed> <allow_auto_download>"
        )

    model = argv[1].strip().lower()
    input_path = Path(argv[2])
    n_jobs = max(1, int(argv[3]))
    kv_cache = argv[4].strip().lower()
    max_train_rows = int(argv[5])
    score_chunk_size = int(argv[6])
    n_estimators = int(argv[7])
    batch_size = int(argv[8])
    seed = int(argv[9])
    allow_auto_download = argv[10] == "1"

    # Pin OpenMP/BLAS threads before importing torch or lightgbm.
    _set_thread_env(n_jobs)

    import numpy as np
    from sklearn.metrics import roc_auc_score

    train_df, oot_df = _load_eligible_splits(input_path)
    X_oot = oot_df[FEATURE_COLS]
    y_oot = oot_df["y_pay_and_retain"].to_numpy(dtype=int)

    if model == "tabicl":
        import torch
        from sklearn.model_selection import train_test_split
        from tabicl import TabICLClassifier

        torch.set_num_threads(n_jobs)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        if max_train_rows > 0 and len(train_df) > max_train_rows:
            try:
                train_df, _ = train_test_split(
                    train_df,
                    train_size=max_train_rows,
                    stratify=train_df["y_pay_and_retain"],
                    random_state=seed,
                )
                train_df = train_df.reset_index(drop=True)
            except ValueError:
                train_df = train_df.sample(n=max_train_rows, random_state=seed).reset_index(drop=True)

        X_train = train_df[FEATURE_COLS]
        y_train = train_df["y_pay_and_retain"].to_numpy(dtype=int)
        kv_arg: bool | str = False if kv_cache in {"none", "false", "-"} else kv_cache

        clf = TabICLClassifier(
            n_estimators=n_estimators,
            batch_size=batch_size,
            kv_cache=kv_arg,
            checkpoint_version=TABICL_V2_CHECKPOINT,
            model_path=os.environ.get("TABICL_MODEL_PATH"),
            device="cpu",
            allow_auto_download=allow_auto_download,
            random_state=seed,
            n_jobs=n_jobs,
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        if score_chunk_size > 0 and len(X_oot) > score_chunk_size:
            chunks = [
                np.asarray(clf.predict_proba(X_oot.iloc[i : i + score_chunk_size])[:, 1], dtype=float)
                for i in range(0, len(X_oot), score_chunk_size)
            ]
            probs = np.concatenate(chunks, axis=0)
        else:
            probs = np.asarray(clf.predict_proba(X_oot)[:, 1], dtype=float)
        t_pred = time.perf_counter() - t1

    elif model == "lgbm":
        from lightgbm import LGBMClassifier

        X_train = train_df[FEATURE_COLS]
        y_train = train_df["y_pay_and_retain"].to_numpy(dtype=int)
        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=max(5, min(20, len(X_train) // 20)),
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = np.asarray(clf.predict_proba(X_oot)[:, 1], dtype=float)
        t_pred = time.perf_counter() - t1

    else:
        raise SystemExit(f"Unsupported model={model!r}. Expected 'tabicl' or 'lgbm'.")

    total_s = t_fit + t_pred
    oot_rows_per_sec = len(oot_df) / max(t_pred, 1e-6)
    est_100k_oot_min = (100_000.0 / oot_rows_per_sec) / 60.0
    auc = float(roc_auc_score(y_oot, probs)) if len(np.unique(y_oot)) >= 2 else float("nan")

    payload = {
        "train_used": int(len(train_df)),
        "oot_scored": int(len(oot_df)),
        "fit_s": float(t_fit),
        "predict_s": float(t_pred),
        "total_s": float(total_s),
        "oot_rows_per_sec": float(oot_rows_per_sec),
        "est_100k_oot_min": float(est_100k_oot_min),
        "peak_rss_mb": _peak_rss_mb(),
        "auc": auc,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main(sys.argv)
