"""Synthetic card-level annual fee dataset with auto-waiver pool filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CARD_TIERS = ["Classic", "Gold", "Platinum", "Signature", "Infinite"]
TIER_AF_HKD = {
    "Classic": 600.0,
    "Gold": 1200.0,
    "Platinum": 1800.0,
    "Signature": 3800.0,
    "Infinite": 6800.0,
}
CARD_TYPES = ["Cashback", "Miles", "CoBrand", "Premier"]

CATEGORICAL_COLS = ["card_tier", "card_type"]

# Clean card-level & fee-stickiness features (no branch IDs, no contemporaneous leakage).
FEATURE_COLS = [
    # Card attributes
    "card_tier",
    "card_type",
    "billed_af_hkd",
    "mob",
    "is_principal_card",
    "is_autopay",
    # Historical AF & waiver habits
    "prior_af_paid_cnt_3y",
    "prior_waiver_req_cnt_3y",
    "prior_waiver_success_rate",
    "days_bill_to_call_last_af",
    # Card stickiness & switching cost
    "card_share_of_wallet",
    "has_recurring_bind",
    "benefit_redemptions_12m",
    # Ratios & spend trends
    "credit_limit_hkd",
    "spend_12m_hkd",
    "credit_utilization",
    "spend_trend_3m_vs_12m",
    "af_to_spend_ratio",
    "total_aum_hkd",
    "af_to_aum_ratio",
    # Channel & bill sensitivity
    "app_bill_views_6m",
    "cs_inquiry_cnt_6m",
]

METADATA_AND_TARGET_COLS = [
    "card_id",
    "customer_id",
    "snapshot_month",
    "split",
    "auto_waiver_eligible",
    "paid_af",
    "retained_6m",
    "post_fee_active",
    "y_pay_and_retain",
    "realized_af_hkd",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _solve_intercept(latent: np.ndarray, target_rate: float) -> float:
    """Find scalar intercept b such that mean(sigmoid(latent + b)) ~= target_rate."""
    lo, hi = -20.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(_sigmoid(latent + mid).mean()) < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _generate_cohort(
    n: int,
    split: str,
    months: list[str],
    rng: np.random.Generator,
    id_offset: int,
    drift: float,
) -> pd.DataFrame:
    tiers = rng.choice(CARD_TIERS, size=n, p=[0.28, 0.25, 0.25, 0.14, 0.08])
    types = rng.choice(CARD_TYPES, size=n, p=[0.35, 0.28, 0.22, 0.15])
    billed_af = np.array([TIER_AF_HKD[t] for t in tiers], dtype=float)

    # First-year cards (mob < 12) will be flagged auto-waiver eligible.
    mob = rng.integers(3, 96, size=n)
    is_principal = rng.binomial(1, 0.86, size=n)
    is_autopay = rng.binomial(1, 0.42, size=n)

    # Historical AF & waiver habits (prior years only — no contemporaneous leakage).
    max_years = np.clip((mob - 1) // 12, 0, 3)
    prior_waiver_req = rng.binomial(np.maximum(max_years, 0), 0.52)
    prior_af_paid = np.clip(max_years - rng.binomial(prior_waiver_req, 0.80), 0, 3)

    prior_waiver_success_rate = np.full(n, np.nan, dtype=float)
    days_bill_to_call = np.full(n, np.nan, dtype=float)
    called_mask = prior_waiver_req > 0
    prior_waiver_success_rate[called_mask] = np.clip(
        rng.beta(4.0, 1.8, size=called_mask.sum()), 0.0, 1.0
    )
    days_bill_to_call[called_mask] = np.clip(
        rng.gamma(shape=2.2, scale=6.5, size=called_mask.sum()), 1.0, 60.0
    )

    # Card stickiness & switching cost.
    card_share_of_wallet = np.clip(rng.beta(2.0, 2.5, size=n), 0.01, 1.0)
    has_recurring_bind = rng.binomial(1, 0.34, size=n)
    benefit_redemptions = rng.poisson(
        np.where(np.isin(tiers, ["Signature", "Infinite"]), 2.2, 0.7)
        + np.where(types == "Miles", 0.8, 0.2)
    )

    # Limit, spend, ratios, and AUM (~8% missing for card-only customers).
    tier_limit_mult = np.select(
        [tiers == "Classic", tiers == "Gold", tiers == "Platinum", tiers == "Signature"],
        [45_000.0, 80_000.0, 140_000.0, 260_000.0],
        default=420_000.0,
    )
    credit_limit = np.round(tier_limit_mult * rng.lognormal(0.0, 0.35, size=n), -2)
    utilization_raw = np.clip(rng.beta(1.8, 3.8, size=n), 0.005, 0.98)
    spend_12m = np.round(credit_limit * utilization_raw * rng.uniform(0.6, 2.2, size=n), 2)
    credit_utilization = np.round(spend_12m / np.maximum(credit_limit, 1.0), 4)
    spend_trend_3m_vs_12m = np.round(np.clip(rng.lognormal(0.0, 0.35, size=n), 0.05, 3.5), 4)
    af_to_spend_ratio = np.round(billed_af / np.maximum(spend_12m, 500.0), 4)

    total_aum = np.round(
        rng.lognormal(mean=11.6, sigma=1.15, size=n)
        * np.where(np.isin(tiers, ["Signature", "Infinite"]), 2.0, 1.0),
        2,
    )
    aum_missing = rng.random(n) < 0.08
    total_aum[aum_missing] = np.nan
    af_to_aum_ratio = np.round(billed_af / np.maximum(total_aum, 1000.0), 6)

    # Channel & bill sensitivity.
    app_bill_views_6m = rng.poisson(4.5, size=n)
    cs_inquiry_cnt_6m = rng.poisson(0.6, size=n)

    # Rule-based auto-waiver eligibility (excluded before modeling & OOT scoring).
    high_spend_waive = spend_12m >= np.where(
        np.isin(tiers, ["Signature", "Infinite"]), 280_000.0, 150_000.0
    )
    high_aum_waive = np.nan_to_num(total_aum, nan=0.0) >= 1_200_000.0
    auto_waiver_eligible = (mob < 12) | high_spend_waive | high_aum_waive

    # Normalize key drivers for clean structural log-odds.
    d2c_filled = np.nan_to_num(days_bill_to_call, nan=22.0)
    waiver_sr_filled = np.nan_to_num(prior_waiver_success_rate, nan=0.45)
    high_lim_low_util = ((credit_limit > 180_000.0) & (credit_utilization < 0.25)).astype(float)
    is_high_tier = np.isin(tiers, ["Signature", "Infinite"]).astype(float)
    # Mild inverse AF pressure so prob-only ranking favors cheaper cards, exposing revenue lift gap.
    log_af_centered = np.log(billed_af) - np.log(1800.0)

    pay_latent = (
        0.95 * is_autopay
        + 0.72 * prior_af_paid
        - 0.85 * prior_waiver_req
        - 0.75 * waiver_sr_filled * (prior_waiver_req > 0)
        + 0.055 * (d2c_filled - 15.0) * (prior_waiver_req > 0)
        + 0.48 * np.minimum(benefit_redemptions, 5)
        + 0.75 * has_recurring_bind
        + 1.10 * card_share_of_wallet
        - 0.14 * np.clip(app_bill_views_6m - 4.0, -3.0, 12.0)
        - 0.45 * cs_inquiry_cnt_6m
        - 0.55 * high_lim_low_util
        - 0.42 * np.clip(af_to_spend_ratio, 0.0, 1.5)
        - 0.28 * log_af_centered
        + 0.45 * (is_high_tier * (benefit_redemptions >= 3))
        + 0.22 * (types == "Miles") * (benefit_redemptions >= 1)
        + drift
        + rng.normal(0.0, 0.65, size=n)
    )

    retain_latent = (
        0.90 * card_share_of_wallet
        + 0.70 * has_recurring_bind
        + 0.42 * np.minimum(benefit_redemptions, 4)
        + 0.35 * np.log(spend_trend_3m_vs_12m)
        - 0.35 * np.clip(af_to_spend_ratio, 0.0, 1.5)
        - 0.25 * cs_inquiry_cnt_6m
        + 0.30 * is_principal
        + 0.5 * drift
        + rng.normal(0.0, 0.55, size=n)
    )

    active_latent = (
        0.85 * card_share_of_wallet
        + 0.65 * has_recurring_bind
        + 0.50 * np.log(spend_trend_3m_vs_12m)
        + 0.35 * np.clip(credit_utilization, 0.0, 1.5)
        + 0.25 * is_autopay
        + rng.normal(0.0, 0.55, size=n)
    )

    eligible_mask = ~auto_waiver_eligible
    pay_b = _solve_intercept(pay_latent[eligible_mask], 0.16)
    ret_b = _solve_intercept(retain_latent[eligible_mask], 0.80)
    act_b = _solve_intercept(active_latent[eligible_mask], 0.78)

    paid_af = np.where(
        auto_waiver_eligible,
        0,
        rng.binomial(1, _sigmoid(pay_latent + pay_b)),
    )
    retained_6m = rng.binomial(1, _sigmoid(retain_latent + ret_b))
    post_fee_active = rng.binomial(1, _sigmoid(active_latent + act_b))
    y_pay_and_retain = ((paid_af == 1) & (retained_6m == 1) & (post_fee_active == 1)).astype(int)
    realized_af = np.where(y_pay_and_retain == 1, billed_af, 0.0)

    customer_pool = max(int(n * 0.78), 1)
    df = pd.DataFrame(
        {
            "card_id": [f"CARD_{id_offset + i:06d}" for i in range(n)],
            "customer_id": [f"CUST_{id_offset + int(c):06d}" for c in rng.integers(0, customer_pool, size=n)],
            "snapshot_month": rng.choice(months, size=n),
            "split": split,
            "auto_waiver_eligible": auto_waiver_eligible,
            "card_tier": pd.Categorical(tiers, categories=CARD_TIERS),
            "card_type": pd.Categorical(types, categories=CARD_TYPES),
            "billed_af_hkd": billed_af,
            "mob": mob,
            "is_principal_card": is_principal,
            "is_autopay": is_autopay,
            "prior_af_paid_cnt_3y": prior_af_paid,
            "prior_waiver_req_cnt_3y": prior_waiver_req,
            "prior_waiver_success_rate": np.round(prior_waiver_success_rate, 4),
            "days_bill_to_call_last_af": np.round(days_bill_to_call, 1),
            "card_share_of_wallet": np.round(card_share_of_wallet, 4),
            "has_recurring_bind": has_recurring_bind,
            "benefit_redemptions_12m": benefit_redemptions,
            "credit_limit_hkd": credit_limit,
            "spend_12m_hkd": spend_12m,
            "credit_utilization": credit_utilization,
            "spend_trend_3m_vs_12m": spend_trend_3m_vs_12m,
            "af_to_spend_ratio": af_to_spend_ratio,
            "total_aum_hkd": total_aum,
            "af_to_aum_ratio": af_to_aum_ratio,
            "app_bill_views_6m": app_bill_views_6m,
            "cs_inquiry_cnt_6m": cs_inquiry_cnt_6m,
            "paid_af": paid_af.astype(int),
            "retained_6m": retained_6m.astype(int),
            "post_fee_active": post_fee_active.astype(int),
            "y_pay_and_retain": y_pay_and_retain,
            "realized_af_hkd": realized_af,
        }
    )
    return df


def generate_card_fee_dataset(
    n_train: int = 2400,
    n_oot: int = 2400,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 2024 train and 2025 OOT synthetic card-level cohorts."""
    rng = np.random.default_rng(seed)
    months_2024 = [f"2024-{m:02d}" for m in range(1, 13)]
    months_2025 = [f"2025-{m:02d}" for m in range(1, 13)]
    train_df = _generate_cohort(n_train, "train", months_2024, rng, id_offset=0, drift=0.0)
    oot_df = _generate_cohort(n_oot, "oot", months_2025, rng, id_offset=n_train, drift=-0.12)
    combined = pd.concat([train_df, oot_df], ignore_index=True)
    for col in CATEGORICAL_COLS:
        cats = CARD_TIERS if col == "card_tier" else CARD_TYPES
        combined[col] = pd.Categorical(combined[col], categories=cats)
    return combined


def _normalize_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float) != 0
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y", "t"})
    )


def _read_tabular_path(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.is_dir():
        parquet_files = sorted(
            f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in {".parquet", ".pq"}
        )
        if parquet_files:
            return pd.read_parquet(path)
        csv_files = sorted(
            f
            for f in path.rglob("*")
            if f.is_file() and (f.suffix.lower() == ".csv" or "".join(f.suffixes[-2:]).lower() == ".csv.gz")
        )
        if csv_files:
            return pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        raise ValueError(f"No Parquet or CSV files found under directory: {path}")

    suffix = path.suffix.lower()
    suffixes = "".join(path.suffixes[-2:]).lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv" or suffixes == ".csv.gz":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported dataset format for {path}. Expected .parquet, .pq, .csv, or .csv.gz.")


def load_card_fee_dataset(path: str | Path) -> pd.DataFrame:
    """Load PySpark-exported Parquet/CSV file or part-file directory and normalize dtypes."""
    df = _read_tabular_path(Path(path)).copy()

    missing_features = [col for col in FEATURE_COLS if col not in df.columns]
    if missing_features:
        raise ValueError(f"Input dataset is missing required feature columns: {missing_features}")

    if "split" not in df.columns:
        raise ValueError(
            "Input dataset must include a 'split' column with values in {'train', 'oot'} "
            "(use 'oot' for scoring-only runs with --load-model)."
        )

    if "auto_waiver_eligible" not in df.columns:
        df["auto_waiver_eligible"] = False
    else:
        df["auto_waiver_eligible"] = _normalize_bool_series(df["auto_waiver_eligible"])

    if "y_pay_and_retain" in df.columns and "realized_af_hkd" not in df.columns:
        df["realized_af_hkd"] = np.where(
            df["y_pay_and_retain"].fillna(0).astype(float) == 1.0,
            pd.to_numeric(df["billed_af_hkd"], errors="coerce").fillna(0.0),
            0.0,
        )

    known_cats = {"card_tier": CARD_TIERS, "card_type": CARD_TYPES}
    for col in CATEGORICAL_COLS:
        non_null_vals = set(df[col].dropna().astype(str).unique())
        known = known_cats[col]
        if non_null_vals.issubset(set(known)):
            df[col] = pd.Categorical(df[col].where(df[col].isna(), df[col].astype(str)), categories=known)
        else:
            df[col] = pd.Categorical(df[col].where(df[col].isna(), df[col].astype(str)))

    for col in FEATURE_COLS:
        if col in CATEGORICAL_COLS:
            continue
        if pd.api.types.is_object_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="raise")
        if pd.api.types.is_float_dtype(df[col]) and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)

    return df


def filter_eligible_pool(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Exclude rule-based auto-waiver cards before training and OOT scoring."""
    raw_rows = len(df)
    eligible = df.loc[~df["auto_waiver_eligible"]].copy().reset_index(drop=True)
    kept_rows = len(eligible)
    stats = {
        "raw_rows": raw_rows,
        "excluded_auto_waiver": raw_rows - kept_rows,
        "kept_rows": kept_rows,
        "train_kept": int((eligible["split"] == "train").sum()),
        "oot_kept": int((eligible["split"] == "oot").sum()),
    }
    return eligible, stats
