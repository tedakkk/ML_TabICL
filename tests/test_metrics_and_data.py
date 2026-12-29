"""Focused checks for PPT baseline metrics, pool/leakage hygiene, and TabICLv2 inference."""

from __future__ import annotations

import numpy as np
import pytest
from tabicl import TabICLClassifier

from card_fee_tabicl import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    TABICL_V2_CHECKPOINT,
    decile_metrics_from_counts,
    evaluate_ranking,
    filter_eligible_pool,
    generate_card_fee_dataset,
    resolve_tabicl_model_path,
)
from card_fee_tabicl.common.data import METADATA_AND_TARGET_COLS


def test_decile_metrics_match_work_ml_ppt_baseline() -> None:
    # Exact D10 -> D1 counts from Work_ML/card_fee_model_ks_auc_gini.md (74,943 cards, 5,277 respondents).
    totals = [7495, 7494, 7494, 7495, 7494, 7494, 7495, 7494, 7494, 7494]
    positives = [888, 669, 721, 451, 185, 483, 404, 609, 374, 493]

    df, summary = decile_metrics_from_counts(totals, positives)

    assert len(df) == 10
    assert df["decile"].iloc[0] == "D10"
    assert df["decile"].iloc[-1] == "D1"
    assert summary["auc"] == pytest.approx(0.5614, abs=5e-4)
    assert summary["gini"] == pytest.approx(0.1228, abs=5e-4)
    assert summary["max_ks"] == pytest.approx(0.1417, abs=5e-4)
    assert summary["max_ks_decile"] == "D8"
    assert summary["inversions"] > 0


def test_dataset_pool_filter_and_no_leakage() -> None:
    raw = generate_card_fee_dataset(n_train=1200, n_oot=1200, seed=7)
    eligible, stats = filter_eligible_pool(raw)

    assert stats["excluded_auto_waiver"] > 0
    assert (~eligible["auto_waiver_eligible"]).all()
    assert set(eligible["split"].unique()) == {"train", "oot"}
    assert eligible.loc[eligible["split"] == "train", "snapshot_month"].str.startswith("2024-").all()
    assert eligible.loc[eligible["split"] == "oot", "snapshot_month"].str.startswith("2025-").all()

    assert not (set(FEATURE_COLS) & set(METADATA_AND_TARGET_COLS))
    for col in CATEGORICAL_COLS:
        assert str(eligible[col].dtype) == "category"
    assert eligible["days_bill_to_call_last_af"].isna().any()
    assert eligible["total_aum_hkd"].isna().any()

    pos_rate = float(eligible["y_pay_and_retain"].mean())
    assert 0.04 <= pos_rate <= 0.25


def test_tabicl_v2_end_to_end_smoke() -> None:
    raw = generate_card_fee_dataset(n_train=400, n_oot=250, seed=13)
    eligible, _ = filter_eligible_pool(raw)
    train_df = eligible[eligible["split"] == "train"].head(200)
    oot_df = eligible[eligible["split"] == "oot"].head(100)

    clf = TabICLClassifier(
        n_estimators=2,
        model_path=resolve_tabicl_model_path(),
        allow_auto_download=False,
        checkpoint_version=TABICL_V2_CHECKPOINT,
        random_state=13,
    )
    clf.fit(train_df[FEATURE_COLS], train_df["y_pay_and_retain"].to_numpy())
    probs = clf.predict_proba(oot_df[FEATURE_COLS])[:, 1]

    assert probs.shape == (len(oot_df),)
    assert np.isfinite(probs).all()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    res = evaluate_ranking(
        "TabICLv2 Smoke",
        oot_df["y_pay_and_retain"].to_numpy(),
        probs,
        oot_df["realized_af_hkd"].to_numpy(),
    )
    assert len(res["decile_df"]) == 10
    assert 0.0 <= res["auc"] <= 1.0
