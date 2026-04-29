"""Phase 3d — Feature enrichment v3.

Adds behavioural-shape features the v2 matrix doesn't capture:

  - Monthly count distribution shape: skewness, kurtosis, max, peak-month-index
  - Day-of-week and weekday/weekend splits (last 6m + all-time)
  - Day-of-month patterns: 1-7 vs 8-15 vs 16-22 vs 23-end
  - Time-since-last-large-txn (debit > 5000, credit > 5000)
  - Activity streaks: longest consecutive active months in last 24m
  - Type-mix dynamics: change in dominant-type proportion over time
  - Recency-of-peak: months since the customer's max-count month

Loads real_features_v2.parquet, adds 30+ new columns, saves
real_features_v3.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all  # noqa: E402

OUT = ROOT / "artifacts" / "features"
OUT.mkdir(parents=True, exist_ok=True)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


# global hack so build_v3 can pick the right v2 file (synthetic vs real)
cutoff_label_global = {"name": "real"}


def build_v3_enrichment(
    txn: pd.DataFrame, customer_ids: list[str], history_end: pd.Timestamp
) -> pd.DataFrame:
    """Build v3 enrichment features for given cutoff."""
    eps = 1e-9
    txn = txn[txn["TransactionDate"] <= history_end].copy()
    txn["abs_amount"] = txn["TransactionAmount"].abs()
    txn["days_to_cutoff"] = (history_end - txn["TransactionDate"]).dt.days
    txn["dow"] = txn["TransactionDate"].dt.dayofweek
    txn["dom"] = txn["TransactionDate"].dt.day
    txn["year_month"] = txn["TransactionDate"].dt.to_period("M")

    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")

    # =====================================================================
    # 1. Monthly count distribution shape (last 12 months)
    # =====================================================================
    print("    [SHAPE] monthly count distribution shape")
    last_month = history_end.to_period("M")
    target_months = pd.period_range(end=last_month, periods=12, freq="M")
    monthly = (
        txn[txn["year_month"].isin(target_months)]
        .groupby(["UniqueID", "year_month"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=target_months, fill_value=0)
        .reindex(feats.index, fill_value=0)
    )
    monthly_arr = monthly.to_numpy(dtype=np.float64)
    feats["monthly_count_skew_12m"] = stats.skew(monthly_arr, axis=1, bias=False, nan_policy="omit")
    feats["monthly_count_kurt_12m"] = stats.kurtosis(monthly_arr, axis=1, bias=False, nan_policy="omit")
    feats["monthly_count_max_12m"] = monthly_arr.max(axis=1)
    feats["monthly_count_min_12m"] = monthly_arr.min(axis=1)
    feats["monthly_count_range_12m"] = feats["monthly_count_max_12m"] - feats["monthly_count_min_12m"]
    feats["monthly_count_iqr_12m"] = (
        np.percentile(monthly_arr, 75, axis=1) - np.percentile(monthly_arr, 25, axis=1)
    )
    # peak month index: 0 = most recent month, 11 = oldest
    # we want "months since peak" so older = higher value
    rev_monthly = monthly_arr[:, ::-1]  # reverse to recent-first ordering
    peak_idx_recent = np.argmax(rev_monthly, axis=1)  # 0 means peak in most recent month
    feats["months_since_peak"] = peak_idx_recent.astype(float)
    # peak proportion: peak month count / total 12m count
    feats["peak_month_proportion"] = feats["monthly_count_max_12m"] / (
        monthly_arr.sum(axis=1) + eps
    )

    # =====================================================================
    # 2. Day-of-week patterns (all time + last 6m)
    # =====================================================================
    print("    [DOW] day-of-week patterns")
    for window_name, days in [("all", None), ("6m", 186)]:
        if days is None:
            sub = txn
        else:
            sub = txn[txn["days_to_cutoff"] <= days]
        dow_counts = (
            sub.groupby(["UniqueID", "dow"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=range(7), fill_value=0)
            .reindex(feats.index, fill_value=0)
        )
        # weekend ratio
        weekend_count = dow_counts[5].astype(float) + dow_counts[6].astype(float)
        weekday_count = dow_counts[[0, 1, 2, 3, 4]].sum(axis=1).astype(float)
        feats[f"weekend_ratio_{window_name}"] = weekend_count / (weekend_count + weekday_count + eps)
        # specific day counts (last 6m only — keeps feature count down)
        if window_name == "6m":
            for d in range(7):
                feats[f"dow{d}_count_6m"] = dow_counts[d].astype(float)

    # =====================================================================
    # 3. Day-of-month patterns (all time, 4 buckets)
    # =====================================================================
    print("    [DOM] day-of-month patterns")
    txn["dom_bucket"] = pd.cut(txn["dom"], bins=[0, 7, 15, 22, 31], labels=["1_7", "8_15", "16_22", "23_31"])
    for bucket in ["1_7", "8_15", "16_22", "23_31"]:
        sub = txn[txn["dom_bucket"] == bucket]
        feats[f"dom_{bucket}_count_all"] = (
            sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )
        sub6m = sub[sub["days_to_cutoff"] <= 186]
        feats[f"dom_{bucket}_count_6m"] = (
            sub6m.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )
    # month-end concentration ratio: 23-31 / total
    total_dom = sum(feats[f"dom_{b}_count_all"] for b in ["1_7", "8_15", "16_22", "23_31"])
    feats["month_end_concentration_all"] = feats["dom_23_31_count_all"] / (total_dom + eps)
    total_dom_6m = sum(feats[f"dom_{b}_count_6m"] for b in ["1_7", "8_15", "16_22", "23_31"])
    feats["month_end_concentration_6m"] = feats["dom_23_31_count_6m"] / (total_dom_6m + eps)

    # =====================================================================
    # 4. Time-since-last-large signals
    # =====================================================================
    print("    [TIMESINCE] time-since-last-large signals")
    LARGE_THRESHOLD = 5000.0
    # last large debit
    large_debit = txn[(txn["IsDebitCredit"] == "C") & (txn["abs_amount"] > LARGE_THRESHOLD)]  # C=Credit but txn amount sign convention
    # NOTE: per data dictionary, IsDebitCredit "D = Debit (money out), C = Credit (money in)"
    # We want money out > threshold = large debit
    large_debit = txn[(txn["IsDebitCredit"] == "D") & (txn["abs_amount"] > LARGE_THRESHOLD)]
    last_large_debit = (
        large_debit.groupby("UniqueID")["TransactionDate"].max().reindex(feats.index)
    )
    feats["days_since_last_large_debit"] = (
        (history_end - last_large_debit).dt.days.fillna(9999).astype(float)
    )
    feats["any_large_debit_3m"] = (
        large_debit[large_debit["days_to_cutoff"] <= 93]
        .groupby("UniqueID").size().reindex(feats.index, fill_value=0).clip(0, 1).astype(float)
    )
    feats["large_debit_count_all"] = (
        large_debit.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    )

    # last large credit
    large_credit = txn[(txn["IsDebitCredit"] == "C") & (txn["abs_amount"] > LARGE_THRESHOLD)]
    last_large_credit = (
        large_credit.groupby("UniqueID")["TransactionDate"].max().reindex(feats.index)
    )
    feats["days_since_last_large_credit"] = (
        (history_end - last_large_credit).dt.days.fillna(9999).astype(float)
    )
    feats["any_large_credit_3m"] = (
        large_credit[large_credit["days_to_cutoff"] <= 93]
        .groupby("UniqueID").size().reindex(feats.index, fill_value=0).clip(0, 1).astype(float)
    )
    feats["large_credit_count_all"] = (
        large_credit.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    )

    # =====================================================================
    # 5. Activity streak (longest consecutive active months in last 24m)
    # =====================================================================
    print("    [STREAK] activity streaks")
    last_24_months = pd.period_range(end=last_month, periods=24, freq="M")
    monthly_active = (
        txn[txn["year_month"].isin(last_24_months)]
        .groupby(["UniqueID", "year_month"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=last_24_months, fill_value=0)
        .reindex(feats.index, fill_value=0)
    )
    active_arr = (monthly_active.to_numpy() > 0).astype(int)

    # longest run of 1s
    def longest_run(row: np.ndarray) -> int:
        if row.size == 0 or row.sum() == 0:
            return 0
        # Use diff trick
        idx = np.where(row == 1)[0]
        if len(idx) == 0:
            return 0
        breaks = np.where(np.diff(idx) > 1)[0]
        if len(breaks) == 0:
            return len(idx)
        runs = np.split(idx, breaks + 1)
        return max(len(r) for r in runs)

    longest = np.apply_along_axis(longest_run, 1, active_arr)
    feats["longest_active_streak_24m"] = longest.astype(float)
    feats["active_months_24m"] = active_arr.sum(axis=1).astype(float)
    feats["last_3m_active"] = (active_arr[:, -3:].sum(axis=1) > 0).astype(float)
    feats["last_6m_active"] = (active_arr[:, -6:].sum(axis=1) > 0).astype(float)

    # =====================================================================
    # 6. Type-mix dynamics: dominant-type proportion shift
    # =====================================================================
    print("    [TYPEMIX] type-mix dynamics")
    txn["half"] = (txn["days_to_cutoff"] <= 186).astype(int)  # 1 = recent 6m, 0 = older
    type_recent = txn[txn["half"] == 1].groupby(["UniqueID", "TransactionTypeDescription"]).size().unstack(fill_value=0)
    type_older = txn[txn["half"] == 0].groupby(["UniqueID", "TransactionTypeDescription"]).size().unstack(fill_value=0)
    type_recent = type_recent.reindex(feats.index, fill_value=0)
    type_older = type_older.reindex(feats.index, fill_value=0)
    if not type_recent.empty and not type_older.empty:
        # align columns
        all_types = list(set(type_recent.columns) | set(type_older.columns))
        type_recent = type_recent.reindex(columns=all_types, fill_value=0)
        type_older = type_older.reindex(columns=all_types, fill_value=0)

        recent_total = type_recent.sum(axis=1) + eps
        older_total = type_older.sum(axis=1) + eps
        # dominant type stability: max proportion in recent vs older
        feats["dominant_type_recent_prop"] = type_recent.max(axis=1) / recent_total
        feats["dominant_type_older_prop"] = type_older.max(axis=1) / older_total
        feats["dominant_type_shift"] = (
            feats["dominant_type_recent_prop"] - feats["dominant_type_older_prop"]
        )

    # =====================================================================
    # 7. Acceleration: ratio of monthly count growth (recent half vs older half)
    # =====================================================================
    print("    [ACCEL] acceleration features")
    recent_6m = monthly_arr[:, :6].sum(axis=1)  # newest is leftmost? let me check
    older_6m = monthly_arr[:, 6:].sum(axis=1)
    # actually monthly was indexed by target_months (newest LAST), so:
    # monthly_arr[:, -1] = most recent month
    # monthly_arr[:, 0] = oldest
    older_6m_correct = monthly_arr[:, :6].sum(axis=1)
    recent_6m_correct = monthly_arr[:, 6:].sum(axis=1)
    feats["count_acceleration"] = (recent_6m_correct - older_6m_correct) / (
        recent_6m_correct + older_6m_correct + eps
    )
    feats["count_growth_ratio"] = (recent_6m_correct + eps) / (older_6m_correct + eps)

    # =====================================================================
    # 8. Quantile-position features (where does this customer sit in the population?)
    # =====================================================================
    print("    [QUANTILE] population quantile-position features")
    # txn_count_all rank in population
    g_all = txn.groupby("UniqueID").size().reindex(feats.index, fill_value=0)
    feats["count_all_pct_rank"] = g_all.rank(pct=True).astype(float)
    g_3m = txn[txn["days_to_cutoff"] <= 93].groupby("UniqueID").size().reindex(feats.index, fill_value=0)
    feats["count_3m_pct_rank"] = g_3m.rank(pct=True).astype(float)

    # =====================================================================
    # 9. 3-way interactions (curated — each with documented hypothesis)
    # =====================================================================
    print("    [INT3] 3-way interactions")
    # We need access to existing v2 features for the 3-ways. Load them here.
    v2 = pd.read_parquet(OUT / f"{cutoff_label_global['name']}_features_v2.parquet").set_index("UniqueID")

    def get(c: str) -> pd.Series:
        return v2[c].reindex(feats.index).fillna(0.0)

    # Helper: collect all v2 features for the customers
    age = get("age_capped")
    tenure = get("customer_tenure_months")
    income_log = get("income_log")
    cnt3 = get("txn_count_3m")
    cnt12 = get("txn_count_12m")
    amt_mean = get("txn_abs_amount_mean_all")
    bal_mean = get("bal_mean_all")
    debit_ratio = get("debit_ratio_count_3m")
    cv12 = get("txn_count_cv_12m")
    has_mortgage = get("has_mortgages")
    active12 = get("txn_active_months_12m")
    type_entropy = get("txn_type_entropy_all")

    # weekend_ratio and month_end_concentration are just-built; pull from feats
    weekend_ratio = feats["weekend_ratio_all"]
    month_end_conc = feats["month_end_concentration_all"]
    monthly_skew = feats["monthly_count_skew_12m"]
    streak = feats["longest_active_streak_24m"]

    # H1: lifecycle × maturity × activity — young high-activity newcomers vs old
    # high-activity veterans behave differently
    feats["int3_age_tenure_count3m"] = age * tenure * cnt3

    # H2: wealth × frequency × magnitude — high-income/high-freq/high-amount
    # customers have different forward dynamics
    feats["int3_income_count3m_amtmean"] = income_log * cnt3 * amt_mean

    # H3: demographic × product holding × activity
    feats["int3_age_mortgage_count3m"] = age * has_mortgage * cnt3

    # H4: balance × outflow × activity — captures spending capacity dynamics
    feats["int3_bal_debitratio_count3m"] = bal_mean * debit_ratio * cnt3

    # H5: timing pattern signature: weekend × month-end concentration × activity
    feats["int3_weekend_monthend_count3m"] = weekend_ratio * month_end_conc * cnt3

    # H6: stability × maturity × current — long-tenured stable customers are
    # more predictable than new erratic ones
    feats["int3_cv12_tenure_count3m"] = cv12 * tenure * cnt3

    # H7: behaviour diversity × engagement breadth × activity
    feats["int3_entropy_active12_count3m"] = type_entropy * active12 * cnt3

    # H8: short-term × long-term ratio × demographic — recent vs typical
    # interpreted through age lens
    feats["int3_count3m_count12m_age"] = (cnt3 / (cnt12 + eps)) * cnt12 * age

    # H9: engagement consistency × shape × activity — distribution-shape signal
    feats["int3_streak_skew_count3m"] = streak * monthly_skew * cnt3

    # H10: amount × count × tenure — total transactional value × maturity
    feats["int3_amtmean_count3m_tenure"] = amt_mean * cnt3 * tenure

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"    [V3] {feats.shape[1]} new features (incl. 10 3-way interactions)")
    return feats.reset_index()


def main() -> None:
    banner("Phase 3d — Feature enrichment v3 (shape, day-patterns, time-since, streaks)")

    data = load_all()
    train_ids = data["train"]["UniqueID"].tolist()
    test_ids = data["test"]["UniqueID"].tolist()
    all_ids = train_ids + test_ids

    for cutoff_label, cutoff in [
        ("synthetic", pd.Timestamp("2015-07-31")),
        ("real", pd.Timestamp("2015-10-31")),
    ]:
        banner(f"Enriching {cutoff_label} (cutoff {cutoff.date()})")
        cutoff_label_global["name"] = cutoff_label
        existing = pd.read_parquet(OUT / f"{cutoff_label}_features_v2.parquet")
        new_feats = build_v3_enrichment(data["txn"], all_ids, cutoff)

        merged = existing.merge(new_feats, on="UniqueID", how="left")
        for c in merged.columns:
            if c == "UniqueID":
                continue
            merged[c] = merged[c].astype(np.float64).fillna(0.0)

        out_path = OUT / f"{cutoff_label}_features_v3.parquet"
        merged.to_parquet(out_path)
        print(f"  → saved {out_path}  shape={merged.shape}")
        print(f"     {merged.shape[1] - existing.shape[1]} new features added")


if __name__ == "__main__":
    main()
