"""Phase 3 — Feature Engineering.

Builds two parallel feature matrices for ALL 11,944 customers:

  - artifacts/features/synthetic_features.parquet
      cutoff = 2015-07-31. Use this matrix to predict the synthetic Aug-Oct 2015
      target. This is our hyperparameter / feature-selection tuning playground.

  - artifacts/features/real_features.parquet
      cutoff = 2015-10-31. Use this matrix to predict the real Nov 2015 - Jan 2016
      target for submission.

Each matrix uses the SAME feature definitions; only the date cutoff differs. This
guarantees no leakage from the val period into val features.

Feature groups (all per-customer):
  TXN-AGG       counts/sums/means/std/min/max over windows {1m, 2m, 3m, 6m, 12m, all}
  TXN-DC        debit vs credit splits over the same windows
  TXN-MONTHLY   per-month counts/amounts for last 12 calendar months
  TXN-TYPE      counts and amounts for each of 13 TransactionTypeDescription values
  TXN-DYN       trend slopes, monthly CV, active months, days since last/first txn
  TXN-BAL       statement-balance dynamics (mean/std/min/max/last)
  DEMO          age (capped + flag), one-hot demographics, AnnualGrossIncome
  FIN           per-product NII/NIR aggregates + has_product flags
  INT           hand-crafted interactions (each with documented rationale)

Identifier columns (UniqueID, AccountID, BirthDate, raw timestamps) are explicitly
dropped before save.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all  # noqa: E402

OUT = ROOT / "artifacts" / "features"
OUT.mkdir(parents=True, exist_ok=True)

WINDOWS_DAYS = {"1m": 31, "2m": 62, "3m": 93, "6m": 186, "12m": 365}
RARE_CITY_THRESHOLD = 50  # cities with fewer customers → "OTHER"


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


# =============================================================================
# 1. Transaction features
# =============================================================================
def build_txn_features(
    txn: pd.DataFrame, customer_ids: list[str], history_end: pd.Timestamp
) -> pd.DataFrame:
    """Per-customer transaction aggregates with `history_end` as the date cutoff."""
    txn = txn[txn["TransactionDate"] <= history_end].copy()
    txn["days_to_cutoff"] = (history_end - txn["TransactionDate"]).dt.days
    txn["abs_amount"] = txn["TransactionAmount"].abs()

    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")

    # ---- TXN-AGG: count/sum/mean/std/min/max per window -------------------
    print("    [TXN-AGG] all-time aggregates")
    g_all = txn.groupby("UniqueID")
    feats["txn_count_all"] = g_all.size().reindex(feats.index, fill_value=0).astype(float)
    feats["txn_amount_sum_all"] = g_all["TransactionAmount"].sum().reindex(feats.index, fill_value=0)
    feats["txn_amount_mean_all"] = g_all["TransactionAmount"].mean().reindex(feats.index, fill_value=0)
    feats["txn_amount_std_all"] = g_all["TransactionAmount"].std().reindex(feats.index, fill_value=0)
    feats["txn_amount_median_all"] = g_all["TransactionAmount"].median().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_sum_all"] = g_all["abs_amount"].sum().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_mean_all"] = g_all["abs_amount"].mean().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_max_all"] = g_all["abs_amount"].max().reindex(feats.index, fill_value=0)

    print("    [TXN-AGG] windowed aggregates", end=" ")
    for window_name, days in WINDOWS_DAYS.items():
        print(window_name, end=" ", flush=True)
        sub = txn[txn["days_to_cutoff"] <= days]
        sg = sub.groupby("UniqueID")
        feats[f"txn_count_{window_name}"] = sg.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_sum_{window_name}"] = sg["TransactionAmount"].sum().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_mean_{window_name}"] = sg["TransactionAmount"].mean().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_std_{window_name}"] = sg["TransactionAmount"].std().reindex(feats.index, fill_value=0)
        feats[f"txn_abs_amount_sum_{window_name}"] = sg["abs_amount"].sum().reindex(feats.index, fill_value=0)
    print()

    # ---- TXN-DC: debit vs credit splits per window -----------------------
    print("    [TXN-DC] debit/credit splits")
    debit = txn[txn["IsDebitCredit"] == "D"]
    credit = txn[txn["IsDebitCredit"] == "C"]
    for label, sub in (("debit", debit), ("credit", credit)):
        sg_all = sub.groupby("UniqueID")
        feats[f"txn_count_{label}_all"] = sg_all.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_{label}_all"] = sg_all["abs_amount"].sum().reindex(feats.index, fill_value=0)
        for window_name, days in WINDOWS_DAYS.items():
            sw = sub[sub["days_to_cutoff"] <= days]
            sgw = sw.groupby("UniqueID")
            feats[f"txn_count_{label}_{window_name}"] = (
                sgw.size().reindex(feats.index, fill_value=0).astype(float)
            )
            feats[f"txn_amount_{label}_{window_name}"] = (
                sgw["abs_amount"].sum().reindex(feats.index, fill_value=0)
            )

    # ratios — debit / total count
    eps = 1e-9
    for window_name in list(WINDOWS_DAYS) + ["all"]:
        d_col = f"txn_count_debit_{window_name}"
        c_col = f"txn_count_credit_{window_name}"
        tot_col = f"txn_count_{window_name}"
        feats[f"debit_ratio_count_{window_name}"] = feats[d_col] / (feats[tot_col] + eps)
        feats[f"debit_ratio_amount_{window_name}"] = feats[f"txn_amount_debit_{window_name}"] / (
            feats[f"txn_amount_debit_{window_name}"] + feats[f"txn_amount_credit_{window_name}"] + eps
        )

    # ---- TXN-MONTHLY: per-month counts for last 12 calendar months -------
    print("    [TXN-MONTHLY] per-month counts last 12 months")
    last_month = history_end.to_period("M")
    target_months = pd.period_range(end=last_month, periods=12, freq="M")
    txn["year_month"] = txn["TransactionDate"].dt.to_period("M")
    month_counts = (
        txn[txn["year_month"].isin(target_months)]
        .groupby(["UniqueID", "year_month"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=target_months, fill_value=0)
        .reindex(feats.index, fill_value=0)
    )
    # name as offsets from cutoff: m01 = most recent month, m12 = oldest
    for offset, period in enumerate(reversed(target_months), start=1):
        feats[f"txn_count_m{offset:02d}"] = month_counts[period].astype(float)

    month_amounts = (
        txn[txn["year_month"].isin(target_months)]
        .groupby(["UniqueID", "year_month"])["abs_amount"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=target_months, fill_value=0)
        .reindex(feats.index, fill_value=0)
    )
    for offset, period in enumerate(reversed(target_months), start=1):
        feats[f"txn_abs_amount_m{offset:02d}"] = month_amounts[period].astype(float)

    # ---- TXN-DYN: trend slopes + active months ---------------------------
    print("    [TXN-DYN] trends, slopes, stability")
    monthly_count_cols_3m = [f"txn_count_m{i:02d}" for i in range(1, 4)]
    monthly_count_cols_6m = [f"txn_count_m{i:02d}" for i in range(1, 7)]
    monthly_count_cols_12m = [f"txn_count_m{i:02d}" for i in range(1, 13)]

    def slope_of_rows(values: np.ndarray) -> np.ndarray:
        """Compute least-squares slope across columns (newest=0, oldest=N-1).
        Slope > 0 means counts INCREASING toward present (recent month is m01).
        We reverse to make older→newer chronological so slope > 0 = upward trend.
        """
        # values: rows are customers, cols are months from m01 (recent) to mNN (oldest)
        # reverse to chronological: m12, m11, ..., m01
        rev = values[:, ::-1].astype(float)
        x = np.arange(rev.shape[1], dtype=float)
        x_mean = x.mean()
        x_dev = x - x_mean
        denom = (x_dev**2).sum()
        y_mean = rev.mean(axis=1, keepdims=True)
        y_dev = rev - y_mean
        slope = (y_dev * x_dev).sum(axis=1) / denom
        return slope

    feats["txn_count_slope_3m"] = slope_of_rows(feats[monthly_count_cols_3m].to_numpy())
    feats["txn_count_slope_6m"] = slope_of_rows(feats[monthly_count_cols_6m].to_numpy())
    feats["txn_count_slope_12m"] = slope_of_rows(feats[monthly_count_cols_12m].to_numpy())

    # CV of monthly counts (last 12 months)
    monthly_12 = feats[monthly_count_cols_12m].to_numpy()
    means_12 = monthly_12.mean(axis=1)
    stds_12 = monthly_12.std(axis=1)
    feats["txn_count_cv_12m"] = stds_12 / (means_12 + eps)

    # active months in last 12
    feats["txn_active_months_12m"] = (monthly_12 > 0).sum(axis=1).astype(float)
    feats["txn_active_months_6m"] = (
        (feats[monthly_count_cols_6m].to_numpy() > 0).sum(axis=1).astype(float)
    )
    feats["txn_active_months_3m"] = (
        (feats[monthly_count_cols_3m].to_numpy() > 0).sum(axis=1).astype(float)
    )

    # days since last/first transaction
    last_txn = g_all["TransactionDate"].max().reindex(feats.index)
    first_txn = g_all["TransactionDate"].min().reindex(feats.index)
    feats["days_since_last_txn"] = (history_end - last_txn).dt.days.fillna(9999).astype(float)
    feats["days_since_first_txn"] = (history_end - first_txn).dt.days.fillna(0).astype(float)
    feats["customer_tenure_months"] = feats["days_since_first_txn"] / 30.44

    # ---- TXN-BAL: statement balance dynamics -----------------------------
    print("    [TXN-BAL] balance dynamics")
    feats["bal_mean_all"] = g_all["StatementBalance"].mean().reindex(feats.index, fill_value=0)
    feats["bal_std_all"] = g_all["StatementBalance"].std().reindex(feats.index, fill_value=0)
    feats["bal_max_all"] = g_all["StatementBalance"].max().reindex(feats.index, fill_value=0)
    feats["bal_min_all"] = g_all["StatementBalance"].min().reindex(feats.index, fill_value=0)
    last_balance = (
        txn.sort_values(["UniqueID", "TransactionDate"])
        .drop_duplicates("UniqueID", keep="last")
        .set_index("UniqueID")["StatementBalance"]
    )
    feats["bal_last"] = last_balance.reindex(feats.index, fill_value=0)
    feats["bal_range_all"] = feats["bal_max_all"] - feats["bal_min_all"]

    # ---- TXN-TYPE: count + amount per of 13 transaction types ------------
    print("    [TXN-TYPE] per-type counts/amounts")
    txn_types = txn["TransactionTypeDescription"].dropna().unique().tolist()
    for ttype in sorted(txn_types):
        slug = (
            ttype.lower()
            .replace(" & ", "_")
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            .replace("/", "_")
        )
        sub = txn[txn["TransactionTypeDescription"] == ttype]
        # all-time count + amount
        feats[f"type_{slug}_count_all"] = (
            sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )
        feats[f"type_{slug}_amount_all"] = (
            sub.groupby("UniqueID")["abs_amount"].sum().reindex(feats.index, fill_value=0)
        )
        # 3m + 6m count
        for window_name in ("3m", "6m"):
            sw = sub[sub["days_to_cutoff"] <= WINDOWS_DAYS[window_name]]
            feats[f"type_{slug}_count_{window_name}"] = (
                sw.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
            )

    # type Shannon entropy (all-time): how diverse is this customer's txn mix?
    type_count_cols = [c for c in feats.columns if c.startswith("type_") and c.endswith("_count_all")]
    type_counts = feats[type_count_cols].to_numpy()
    type_totals = type_counts.sum(axis=1, keepdims=True)
    type_probs = np.divide(type_counts, np.maximum(type_totals, eps), where=type_totals > 0)
    type_probs = np.where(type_probs > 0, type_probs, eps)
    feats["txn_type_entropy_all"] = -(type_probs * np.log(type_probs)).sum(axis=1)

    # ---- final cleanup of NaN/inf --------------------------------------
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"    [TXN] {feats.shape[1]} features built for {len(feats)} customers")
    return feats.reset_index()


# =============================================================================
# 2. Demographic features
# =============================================================================
def build_demo_features(
    demo: pd.DataFrame, customer_ids: list[str], history_end: pd.Timestamp
) -> pd.DataFrame:
    """Demographics — age (capped), one-hot encodings, income features."""
    d = demo.set_index("UniqueID").reindex(customer_ids).reset_index()

    # age — capped + implausibility flag
    age_raw = (history_end - d["BirthDate"]).dt.days / 365.25
    d["birthdate_implausible"] = ((age_raw < 16) | (age_raw > 100)).astype(float)
    d["age_capped"] = age_raw.clip(lower=16, upper=100).fillna(d.median(numeric_only=True).get("age_capped", 45))
    if d["age_capped"].isna().any():
        d["age_capped"] = d["age_capped"].fillna(45.0)

    # AnnualGrossIncome — log-transform + missing flag + sentinel
    d["income_missing"] = d["AnnualGrossIncome"].isna().astype(float)
    d["income_log"] = np.log1p(d["AnnualGrossIncome"].fillna(0.0))
    d["income_raw"] = d["AnnualGrossIncome"].fillna(0.0)

    # Rare-category bucketing for ResidentialCityName
    city_counts = d["ResidentialCityName"].value_counts()
    rare_cities = set(city_counts[city_counts < RARE_CITY_THRESHOLD].index)
    d["city_bucketed"] = d["ResidentialCityName"].where(
        ~d["ResidentialCityName"].isin(rare_cities), "OTHER"
    ).fillna("MISSING")

    # one-hot
    onehot_cols = [
        "Gender",
        "IncomeCategory",
        "CustomerStatus",
        "ClientType",
        "MaritalStatus",
        "OccupationCategory",
        "IndustryCategory",
        "CustomerBankingType",
        "CustomerOnboardingChannel",
        "CountryCodeNationality",
        "LowIncomeFlag",
        "CertificationTypeDescription",
        "ContactPreference",
        "city_bucketed",
    ]
    for c in onehot_cols:
        d[c] = d[c].fillna("MISSING").astype(str)
    one_hot = pd.get_dummies(d[onehot_cols], prefix=onehot_cols, dummy_na=False, dtype=float)

    # numeric demographic features
    numeric_demo = d[
        [
            "UniqueID",
            "age_capped",
            "birthdate_implausible",
            "income_log",
            "income_raw",
            "income_missing",
        ]
    ].copy()

    out = pd.concat([numeric_demo.set_index("UniqueID"), one_hot.set_index(d["UniqueID"])], axis=1)
    out.index.name = "UniqueID"
    print(f"    [DEMO] {out.shape[1]} features built (age + one-hot + income)")
    return out.reset_index()


# =============================================================================
# 3. Financials features
# =============================================================================
def build_fin_features(
    fin: pd.DataFrame, customer_ids: list[str], history_end: pd.Timestamp
) -> pd.DataFrame:
    """Per-product NetInterestIncome / NetInterestRevenue aggregates + flags."""
    f = fin[fin["RunDate"] <= history_end].copy()
    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")

    # has_financials flag
    fin_customers = set(f["UniqueID"].unique())
    feats["has_financials"] = feats.index.map(lambda x: float(x in fin_customers))

    # per-product aggregates
    products = ["Transactional", "Investments", "Mortgages"]
    for product in products:
        slug = product.lower()
        sub = f[f["Product"] == product]
        feats[f"has_{slug}"] = (
            (sub.groupby("UniqueID").size() > 0).reindex(feats.index, fill_value=False).astype(float)
        )
        sg = sub.groupby("UniqueID")
        feats[f"fin_{slug}_nii_mean"] = sg["NetInterestIncome"].mean().reindex(feats.index, fill_value=0)
        feats[f"fin_{slug}_nii_sum"] = sg["NetInterestIncome"].sum().reindex(feats.index, fill_value=0)
        feats[f"fin_{slug}_nii_std"] = sg["NetInterestIncome"].std().reindex(feats.index, fill_value=0)
        feats[f"fin_{slug}_nir_mean"] = sg["NetInterestRevenue"].mean().reindex(feats.index, fill_value=0)
        feats[f"fin_{slug}_nir_sum"] = sg["NetInterestRevenue"].sum().reindex(feats.index, fill_value=0)
        feats[f"fin_{slug}_records"] = (
            sg.size().reindex(feats.index, fill_value=0).astype(float)
        )

    # account count (distinct AccountID per customer, ignoring nulls)
    f_with_acct = f.dropna(subset=["AccountID"])
    feats["fin_distinct_accounts"] = (
        f_with_acct.groupby("UniqueID")["AccountID"].nunique().reindex(feats.index, fill_value=0).astype(float)
    )

    # last NII/NIR (most recent record per customer)
    f_sorted = f.sort_values(["UniqueID", "RunDate"]).drop_duplicates("UniqueID", keep="last")
    feats["fin_last_nii"] = f_sorted.set_index("UniqueID")["NetInterestIncome"].reindex(feats.index, fill_value=0)
    feats["fin_last_nir"] = f_sorted.set_index("UniqueID")["NetInterestRevenue"].reindex(feats.index, fill_value=0)

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"    [FIN] {feats.shape[1]} features built")
    return feats.reset_index()


# =============================================================================
# 4. Hand-crafted interactions
# =============================================================================
def build_interactions(features: pd.DataFrame) -> pd.DataFrame:
    """Curated cross-features. Each has a documented hypothesis."""
    f = features.set_index("UniqueID").copy()
    eps = 1e-9
    out = pd.DataFrame(index=f.index)

    # H1: high-income customers' baseline frequency scales differently from low-income
    if "income_log" in f.columns and "txn_count_3m" in f.columns:
        out["int_income_x_count3m"] = f["income_log"] * f["txn_count_3m"]
        out["int_income_x_count12m"] = f["income_log"] * f["txn_count_12m"]

    # H2: older customers transact differently from younger at the same income level
    if "age_capped" in f.columns and "txn_count_3m" in f.columns:
        out["int_age_x_count3m"] = f["age_capped"] * f["txn_count_3m"]

    # H3: customers with mortgages have higher baseline activity
    if "has_mortgages" in f.columns and "txn_count_3m" in f.columns:
        out["int_mortgage_x_count3m"] = f["has_mortgages"] * f["txn_count_3m"]

    # H4: low-income flag interacts with txn frequency (likely lower amount, lower freq)
    low_inc_cols = [c for c in f.columns if c.startswith("LowIncomeFlag_") and "Y" in c.upper()]
    if low_inc_cols and "txn_count_3m" in f.columns:
        low_inc = f[low_inc_cols].sum(axis=1).clip(0, 1)
        out["int_lowincome_x_count3m"] = low_inc * f["txn_count_3m"]
        out["int_lowincome_x_amount3m"] = low_inc * f["txn_amount_sum_3m"]

    # H5: debit-heavy customers have different forward dynamics
    if "debit_ratio_count_3m" in f.columns and "txn_count_3m" in f.columns:
        out["int_debitratio_x_count3m"] = f["debit_ratio_count_3m"] * f["txn_count_3m"]

    # H6: balance-to-amount ratio captures liquidity / spending capacity
    if "bal_mean_all" in f.columns and "txn_abs_amount_sum_3m" in f.columns:
        out["int_bal_to_amount3m"] = f["bal_mean_all"] / (f["txn_abs_amount_sum_3m"] + eps)

    # H7: trend × recent activity (accelerating customers behave differently)
    if "txn_count_slope_6m" in f.columns and "txn_count_3m" in f.columns:
        out["int_slope6m_x_count3m"] = f["txn_count_slope_6m"] * f["txn_count_3m"]

    # H8: tenure × recent activity (long-tenured customers may have different stability)
    if "customer_tenure_months" in f.columns and "txn_count_3m" in f.columns:
        out["int_tenure_x_count3m"] = f["customer_tenure_months"] * f["txn_count_3m"]

    # H9: type entropy × volume (diverse-mix high-volume customers vs concentrated)
    if "txn_type_entropy_all" in f.columns and "txn_count_3m" in f.columns:
        out["int_entropy_x_count3m"] = f["txn_type_entropy_all"] * f["txn_count_3m"]

    # H10: age × tenure (lifecycle effect — young customers ramping up)
    if "age_capped" in f.columns and "customer_tenure_months" in f.columns:
        out["int_age_x_tenure"] = f["age_capped"] * f["customer_tenure_months"]

    # H11: income × abs_amount (high earners do larger transactions)
    if "income_log" in f.columns and "txn_abs_amount_mean_all" in f.columns:
        out["int_income_x_amountmean"] = f["income_log"] * f["txn_abs_amount_mean_all"]

    # H12: count1m vs count3m — recency vs steady-state ratio
    if "txn_count_1m" in f.columns and "txn_count_3m" in f.columns:
        out["int_recency_ratio_1m_3m"] = f["txn_count_1m"] / (f["txn_count_3m"] / 3.0 + eps)

    # H13: count3m vs count12m — short-term vs long-term ratio
    if "txn_count_3m" in f.columns and "txn_count_12m" in f.columns:
        out["int_freq_ratio_3m_12m"] = f["txn_count_3m"] / (f["txn_count_12m"] / 4.0 + eps)

    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"    [INT] {out.shape[1]} interaction features built")
    return out.reset_index()


# =============================================================================
# Orchestrator
# =============================================================================
def build_full_matrix(
    data: dict, customer_ids: list[str], history_end: pd.Timestamp, label: str
) -> pd.DataFrame:
    banner(f"Building {label} feature matrix (cutoff={history_end.date()})")

    txn_feats = build_txn_features(data["txn"], customer_ids, history_end)
    demo_feats = build_demo_features(data["demo"], customer_ids, history_end)
    fin_feats = build_fin_features(data["fin"], customer_ids, history_end)

    # merge
    feats = txn_feats.merge(demo_feats, on="UniqueID", how="left").merge(
        fin_feats, on="UniqueID", how="left"
    )

    # build interactions on the merged matrix
    interactions = build_interactions(feats)
    feats = feats.merge(interactions, on="UniqueID", how="left")

    # ---- HARD ASSERT: drop identifier columns -----------------------------
    drop_cols = [c for c in ["AccountID", "BirthDate"] if c in feats.columns]
    if drop_cols:
        feats = feats.drop(columns=drop_cols)
    # UniqueID is the join key; we keep it for now and drop at modeling time

    # final clean-up
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # assert no string/object cols other than UniqueID
    non_numeric = [
        c for c in feats.columns
        if c != "UniqueID" and not pd.api.types.is_numeric_dtype(feats[c])
    ]
    assert not non_numeric, f"non-numeric feature cols leaked: {non_numeric}"

    # downcast bool / int → float64 for sklearn consistency
    for c in feats.columns:
        if c == "UniqueID":
            continue
        if feats[c].dtype == bool:
            feats[c] = feats[c].astype(float)
        else:
            feats[c] = feats[c].astype(np.float64)

    n_features = feats.shape[1] - 1  # minus UniqueID
    print(f"\n  ✓ {label} matrix built: shape={feats.shape}, features={n_features}")
    return feats


def main() -> None:
    banner("Phase 3: Feature Engineering")

    data = load_all()
    train_ids = data["train"]["UniqueID"].tolist()
    test_ids = data["test"]["UniqueID"].tolist()
    all_ids = train_ids + test_ids

    print(f"  customers: train={len(train_ids)} test={len(test_ids)} total={len(all_ids)}")

    # Synthetic feature matrix — for hyperparameter tuning + greedy forward selection
    synth = build_full_matrix(
        data, all_ids, pd.Timestamp("2015-07-31"), "synthetic (cutoff 2015-07-31)"
    )
    synth_path = OUT / "synthetic_features.parquet"
    synth.to_parquet(synth_path)
    print(f"  → saved {synth_path} ({synth_path.stat().st_size / 1024**2:.1f} MB)")

    # Real feature matrix — for actual submission
    real = build_full_matrix(
        data, all_ids, pd.Timestamp("2015-10-31"), "real (cutoff 2015-10-31)"
    )
    real_path = OUT / "real_features.parquet"
    real.to_parquet(real_path)
    print(f"  → saved {real_path} ({real_path.stat().st_size / 1024**2:.1f} MB)")

    # quick sanity comparison
    banner("Phase 3 sanity")
    assert synth.shape == real.shape, f"feature matrix shape mismatch: {synth.shape} vs {real.shape}"
    assert list(synth.columns) == list(real.columns), "feature column names mismatch"
    print(f"  ✓ shape match: {synth.shape}")
    print(f"  ✓ columns match: {len(synth.columns)} columns")

    # save feature manifest
    manifest = {
        "n_customers": len(all_ids),
        "n_features": synth.shape[1] - 1,
        "feature_groups": {
            "TXN-AGG": [c for c in synth.columns if c.startswith("txn_") and not c.startswith(("txn_count_m", "txn_abs_amount_m", "txn_count_debit", "txn_count_credit", "txn_amount_debit", "txn_amount_credit", "txn_count_slope", "txn_count_cv", "txn_active", "txn_type_entropy"))],
            "TXN-DC": [c for c in synth.columns if c.startswith(("txn_count_debit", "txn_count_credit", "txn_amount_debit", "txn_amount_credit", "debit_ratio"))],
            "TXN-MONTHLY": [c for c in synth.columns if c.startswith(("txn_count_m", "txn_abs_amount_m"))],
            "TXN-DYN": [c for c in synth.columns if c.startswith(("txn_count_slope", "txn_count_cv", "txn_active", "days_since", "customer_tenure"))],
            "TXN-BAL": [c for c in synth.columns if c.startswith("bal_")],
            "TXN-TYPE": [c for c in synth.columns if c.startswith(("type_", "txn_type_entropy"))],
            "DEMO": [c for c in synth.columns if c in ("age_capped", "birthdate_implausible", "income_log", "income_raw", "income_missing") or c.startswith(("Gender_", "IncomeCategory_", "CustomerStatus_", "ClientType_", "MaritalStatus_", "OccupationCategory_", "IndustryCategory_", "CustomerBankingType_", "CustomerOnboardingChannel_", "CountryCodeNationality_", "LowIncomeFlag_", "CertificationTypeDescription_", "ContactPreference_", "city_bucketed_"))],
            "FIN": [c for c in synth.columns if c.startswith(("has_", "fin_"))],
            "INT": [c for c in synth.columns if c.startswith("int_")],
        },
        "synthetic_features_path": str(synth_path.relative_to(ROOT)),
        "real_features_path": str(real_path.relative_to(ROOT)),
    }
    with open(OUT / "feature_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  feature group counts:")
    for group, cols in manifest["feature_groups"].items():
        print(f"    {group:14s}: {len(cols)}")
    print(f"\n  → saved feature manifest")


if __name__ == "__main__":
    main()
