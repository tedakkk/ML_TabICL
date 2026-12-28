"""Banking card-fee ranking metrics: AUC, Gini, KS, decile/tier tables, and AF revenue Lift."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

LEGACY_PPT_BASELINE = {
    "name": "Legacy Work_ML PPT",
    "auc": 0.561,
    "gini": 0.123,
    "ks": 0.142,
    "top10_lift": 1.68,
    "top10_af_lift": 1.38,
    "high_card_lift": 1.44,
    "high_af_lift": 1.33,
    "inversions": 3,
}

COMMERCIAL_GATES = {
    "auc": 0.70,
    "gini": 0.40,
    "ks": 0.25,
    "top10_lift": 2.50,
    "inversions": 1,
}


def decile_metrics_from_counts(
    total_counts: np.ndarray | list[int],
    pos_counts: np.ndarray | list[int],
    af_amounts: np.ndarray | list[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute D10 -> D1 decile metrics and decile-level AUC/Gini/KS from ordered counts."""
    totals = np.asarray(total_counts, dtype=int)
    positives = np.asarray(pos_counts, dtype=int)
    if len(totals) != 10 or len(positives) != 10:
        raise ValueError("Expected exactly 10 ordered deciles (D10 -> D1).")
    if np.any(totals <= 0) or np.any(positives < 0) or np.any(positives > totals):
        raise ValueError("Invalid decile counts.")

    negatives = totals - positives
    total_all = int(totals.sum())
    pos_all = int(positives.sum())
    neg_all = int(negatives.sum())
    base_rate = pos_all / total_all

    response_rate = positives / totals
    lift = response_rate / base_rate if base_rate > 0 else np.zeros(10)
    cum_pos_pct = np.cumsum(positives) / pos_all if pos_all > 0 else np.zeros(10)
    cum_neg_pct = np.cumsum(negatives) / neg_all if neg_all > 0 else np.zeros(10)
    ks = cum_pos_pct - cum_neg_pct

    # Trapezoidal ROC area on decile cumulative shares (matches pairwise decile AUC).
    fpr = np.concatenate(([0.0], cum_neg_pct))
    tpr = np.concatenate(([0.0], cum_pos_pct))
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    gini = 2.0 * auc - 1.0

    ks_idx = int(np.argmax(ks))
    decile_labels = [f"D{k}" for k in range(10, 0, -1)]
    inversions = int(np.sum(response_rate[1:] > response_rate[:-1]))

    data: dict[str, Any] = {
        "decile": decile_labels,
        "cards": totals,
        "positives": positives,
        "negatives": negatives,
        "response_rate": response_rate,
        "lift": lift,
        "cum_pos_pct": cum_pos_pct,
        "cum_neg_pct": cum_neg_pct,
        "ks": ks,
    }

    summary: dict[str, Any] = {
        "total_cards": total_all,
        "total_positives": pos_all,
        "base_rate": base_rate,
        "auc": auc,
        "gini": gini,
        "max_ks": float(ks[ks_idx]),
        "max_ks_decile": decile_labels[ks_idx],
        "top10_lift": float(lift[0]),
        "high_card_lift": float((positives[:3].sum() / totals[:3].sum()) / base_rate) if base_rate > 0 else 0.0,
        "inversions": inversions,
    }

    if af_amounts is not None:
        af = np.asarray(af_amounts, dtype=float)
        if len(af) != 10:
            raise ValueError("Expected exactly 10 AF amount entries.")
        af_all = float(af.sum())
        avg_af_per_pos = np.divide(af, positives, out=np.zeros(10, dtype=float), where=positives > 0)
        af_capture_pct = af / af_all if af_all > 0 else np.zeros(10)
        card_share = totals / total_all
        af_lift = np.divide(af_capture_pct, card_share, out=np.zeros(10, dtype=float), where=card_share > 0)
        data["realized_af_hkd"] = af
        data["avg_af_per_pos"] = avg_af_per_pos
        data["af_capture_pct"] = af_capture_pct
        data["af_lift"] = af_lift
        summary["total_realized_af_hkd"] = af_all
        summary["top10_af_lift"] = float(af_lift[0])
        high_share = totals[:3].sum() / total_all
        summary["high_af_lift"] = float((af[:3].sum() / af_all) / high_share) if af_all > 0 and high_share > 0 else 0.0

    return pd.DataFrame(data), summary


def compute_decile_table(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    realized_af_hkd: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Assign equal-sized D10 -> D1 deciles via stable descending sort (tie-safe)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    af = np.asarray(realized_af_hkd, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    bins = np.array_split(order, 10)
    totals = [len(b) for b in bins]
    positives = [int(y[b].sum()) for b in bins]
    af_sums = [float(af[b].sum()) for b in bins]
    decile_df, _ = decile_metrics_from_counts(totals, positives, af_sums)
    return decile_df


def rollup_tiers(decile_df: pd.DataFrame) -> pd.DataFrame:
    """Roll up D10 -> D1 into High (D10-D8), Mid (D7-D3), and Low (D2-D1)."""
    groups = [
        ("High (D10-D8)", ["D10", "D9", "D8"]),
        ("Mid (D7-D3)", ["D7", "D6", "D5", "D4", "D3"]),
        ("Low (D2-D1)", ["D2", "D1"]),
    ]
    total_cards = float(decile_df["cards"].sum())
    total_pos = float(decile_df["positives"].sum())
    base_rate = total_pos / total_cards if total_cards > 0 else 0.0
    has_af = "realized_af_hkd" in decile_df.columns
    total_af = float(decile_df["realized_af_hkd"].sum()) if has_af else 0.0

    rows = []
    for label, members in groups:
        sub = decile_df[decile_df["decile"].isin(members)]
        cards = int(sub["cards"].sum())
        pos = int(sub["positives"].sum())
        share = cards / total_cards if total_cards > 0 else 0.0
        rate = pos / cards if cards > 0 else 0.0
        row: dict[str, Any] = {
            "tier": label,
            "cards": cards,
            "card_share": share,
            "positives": pos,
            "response_rate": rate,
            "lift": rate / base_rate if base_rate > 0 else 0.0,
        }
        if has_af:
            af = float(sub["realized_af_hkd"].sum())
            af_cap = af / total_af if total_af > 0 else 0.0
            row["realized_af_hkd"] = af
            row["avg_af_per_pos"] = af / pos if pos > 0 else 0.0
            row["af_capture_pct"] = af_cap
            row["af_lift"] = af_cap / share if share > 0 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_ranking(
    name: str,
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    realized_af_hkd: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute exact card-level and decile-level banking evaluation metrics and gates."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    af = np.asarray(realized_af_hkd, dtype=float)

    auc = float(roc_auc_score(y, s))
    gini = 2.0 * auc - 1.0
    fpr, tpr, _ = roc_curve(y, s)
    ks_exact = float(np.max(tpr - fpr))

    decile_df = compute_decile_table(y, s, af)
    _, d_summary = decile_metrics_from_counts(
        decile_df["cards"].to_numpy(),
        decile_df["positives"].to_numpy(),
        decile_df["realized_af_hkd"].to_numpy(),
    )
    tier_df = rollup_tiers(decile_df)

    gates = {
        "auc": auc >= COMMERCIAL_GATES["auc"],
        "gini": gini >= COMMERCIAL_GATES["gini"],
        "ks": ks_exact >= COMMERCIAL_GATES["ks"],
        "top10_lift": d_summary["top10_lift"] >= COMMERCIAL_GATES["top10_lift"],
        "inversions": d_summary["inversions"] <= COMMERCIAL_GATES["inversions"],
    }

    return {
        "name": name,
        "auc": auc,
        "gini": gini,
        "ks": ks_exact,
        "decile_auc": d_summary["auc"],
        "decile_max_ks": d_summary["max_ks"],
        "decile_max_ks_at": d_summary["max_ks_decile"],
        "base_rate": d_summary["base_rate"],
        "top10_lift": d_summary["top10_lift"],
        "top10_af_lift": d_summary["top10_af_lift"],
        "high_card_lift": d_summary["high_card_lift"],
        "high_af_lift": d_summary["high_af_lift"],
        "inversions": d_summary["inversions"],
        "gates": gates,
        "gates_passed": all(gates.values()),
        "decile_df": decile_df,
        "tier_df": tier_df,
    }


def compare_predictions(
    y_true: np.ndarray | pd.Series,
    p_tabicl: np.ndarray | pd.Series,
    p_lgbm: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compare probability calibration, correlation, and Top-10% selection overlap."""
    y = np.asarray(y_true, dtype=int)
    p_t = np.asarray(p_tabicl, dtype=float)
    p_l = np.asarray(p_lgbm, dtype=float)

    s_t = pd.Series(p_t)
    s_l = pd.Series(p_l)
    pearson_r = float(s_t.corr(s_l, method="pearson"))
    spearman_rho = float(s_t.corr(s_l, method="spearman"))

    order_t = np.argsort(-p_t, kind="mergesort")
    order_l = np.argsort(-p_l, kind="mergesort")
    top_t = set(np.array_split(order_t, 10)[0].tolist())
    top_l = set(np.array_split(order_l, 10)[0].tolist())
    top10_overlap = float(len(top_t & top_l) / len(top_t)) if top_t else 0.0

    return {
        "tabicl_brier": float(brier_score_loss(y, p_t)),
        "lgbm_brier": float(brier_score_loss(y, p_l)),
        "mean_abs_diff": float(np.mean(np.abs(p_t - p_l))),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "top10_overlap": top10_overlap,
    }


def _format_decile_md(df: pd.DataFrame) -> str:
    lines = [
        "| Decile | Cards | Pos | Rate | Card Lift | Cum Pos % | Cum Neg % | KS | Realized AF (HKD) | Avg AF/Pos | AF Share % | AF Lift |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['decile']} | {int(r['cards']):,} | {int(r['positives']):,} | "
            f"{r['response_rate']:.2%} | {r['lift']:.2f}x | {r['cum_pos_pct']:.1%} | "
            f"{r['cum_neg_pct']:.1%} | {r['ks']:.1%} | {r['realized_af_hkd']:,.0f} | "
            f"{r['avg_af_per_pos']:,.0f} | {r['af_capture_pct']:.1%} | {r['af_lift']:.2f}x |"
        )
    return "\n".join(lines)


def _format_tier_md(df: pd.DataFrame) -> str:
    lines = [
        "| Tier | Cards | Share | Pos | Rate | Card Lift | Avg AF/Pos | AF Share % | AF Lift |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['tier']} | {int(r['cards']):,} | {r['card_share']:.1%} | {int(r['positives']):,} | "
            f"{r['response_rate']:.2%} | {r['lift']:.2f}x | {r['avg_af_per_pos']:,.0f} | "
            f"{r['af_capture_pct']:.1%} | {r['af_lift']:.2f}x |"
        )
    return "\n".join(lines)


def format_report(
    results: list[dict[str, Any]],
    pool_stats: dict[str, int],
    prediction_comparison: dict[str, float] | None = None,
) -> str:
    """Render a concise Markdown report comparing OOT rankings against the legacy PPT baseline."""
    lines = [
        "# Card Fee Pay-and-Retain Evaluation Report (2025 OOT)",
        "",
        f"Pool hygiene: raw={pool_stats['raw_rows']:,}, excluded auto-waiver="
        f"{pool_stats['excluded_auto_waiver']:,}, eligible={pool_stats['kept_rows']:,} "
        f"(2024 train={pool_stats['train_kept']:,}, 2025 OOT={pool_stats['oot_kept']:,}).",
        "",
        "## Model Comparison vs Legacy Work_ML PPT Baseline",
        "",
        "| Ranking | AUC | Gini | KS | D10 Card Lift | D10 AF Lift | Top-30% Card Lift | Top-30% AF Lift | Inversions | Gates |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| {LEGACY_PPT_BASELINE['name']} (ref) | {LEGACY_PPT_BASELINE['auc']:.3f} | "
        f"{LEGACY_PPT_BASELINE['gini']:.3f} | {LEGACY_PPT_BASELINE['ks']:.1%} | "
        f"{LEGACY_PPT_BASELINE['top10_lift']:.2f}x | {LEGACY_PPT_BASELINE['top10_af_lift']:.2f}x | "
        f"{LEGACY_PPT_BASELINE['high_card_lift']:.2f}x | {LEGACY_PPT_BASELINE['high_af_lift']:.2f}x | "
        f"{LEGACY_PPT_BASELINE['inversions']} | FAIL |",
    ]
    for r in results:
        status = "PASS" if r["gates_passed"] else "FAIL"
        lines.append(
            f"| {r['name']} | {r['auc']:.3f} | {r['gini']:.3f} | {r['ks']:.1%} | "
            f"{r['top10_lift']:.2f}x | {r['top10_af_lift']:.2f}x | "
            f"{r['high_card_lift']:.2f}x | {r['high_af_lift']:.2f}x | "
            f"{r['inversions']} | {status} |"
        )

    lines.append("")
    lines.append(
        "Commercial gates: `AUC >= 0.70`, `Gini >= 0.40`, `KS >= 25%`, "
        "`D10 Card Lift >= 2.50x`, `inversions <= 1`."
    )

    if prediction_comparison is not None:
        lines.extend(
            [
                "",
                "## Prediction Agreement & Calibration (TabICLv2 vs LightGBM)",
                "",
                "| TabICLv2 Brier | LightGBM Brier | Mean \\|Δp\\| | Pearson r | Spearman ρ | Top-10% Overlap |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {prediction_comparison['tabicl_brier']:.4f} | "
                f"{prediction_comparison['lgbm_brier']:.4f} | "
                f"{prediction_comparison['mean_abs_diff']:.4f} | "
                f"{prediction_comparison['pearson_r']:.3f} | "
                f"{prediction_comparison['spearman_rho']:.3f} | "
                f"{prediction_comparison['top10_overlap']:.1%} |",
            ]
        )

    for r in results:
        if r["name"].startswith("TabICLv2") or r["name"] == "LightGBM (Prob)":
            lines.extend(
                [
                    "",
                    f"## {r['name']} — Decile Table (D10 -> D1)",
                    "",
                    _format_decile_md(r["decile_df"]),
                    "",
                    f"### {r['name']} — High / Mid / Low Rollup",
                    "",
                    _format_tier_md(r["tier_df"]),
                ]
            )

    return "\n".join(lines) + "\n"
