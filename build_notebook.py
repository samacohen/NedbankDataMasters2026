"""Build the reproducible E111 pipeline notebook.

Constructs `nedbank_e111_pipeline.ipynb` — a self-contained notebook that
recreates the 12th-place submission from raw data.

Sections:
  0. Setup + library versions
  1. Data loading
  2. Phase 3 — base feature matrix (v1)
  3. Phase 3c — feature enrichment (v2)
  4. Phase 7 — multi-window stack (4 cutoffs)
  5. Phase 25 — AR(p) prediction as a feature
  6. Phase 6 — train 6 GBMs (with AR(p)) + MLP (without)
  7. Phase 28 — E111 ensemble
  8. Submission file
  Appendix — lessons + dead ends documented for transparency
"""

from __future__ import annotations

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text))


# =============================================================================
# Header
# =============================================================================
md("""# Nedbank Transaction Volume Forecasting — Reproducible E111 Pipeline

**Author:** Sam (Zindi handle: samaco) · **Final position:** 12th on private leaderboard

This notebook reproduces the submission `E111_full_arp` end-to-end from the
raw data files provided by the competition.

---

## What this builds

| Submission | Public LB | Private LB | Description |
|---|---|---|---|
| `E111_full_arp` | **0.37797** | (12th place) | 7-model ensemble (6 GBMs with AR(p) feature + MLP) |

**Final formula:**

$$E_{111} = 0.5 \\cdot \\text{v2\\_trio\\_arp} + 0.5 \\cdot \\text{mw\\_quad}$$

where
- `v2_trio_arp = mean(L7arp, L8arp, L10arp)` — three GBMs (LightGBM, CatBoost, XGBoost) trained on the v2 feature matrix at the test cutoff (2015-10-31), each with an `arp_pred` feature added
- `mw_quad = mean(L14arp, L16arp, L17arp, L18)` — three GBMs trained on the multi-window stack with `arp_pred`, plus an MLP trained on the same stack *without* `arp_pred` (we found MLP responds poorly to the feature)

Submission metric: **RMSLE** (root mean squared logarithmic error).

## Pipeline overview

```
                          raw data
                              |
                              v
     +-------- v1 features (script equiv: 03) --------+
     |                                                 |
     v                                                 v
 v2 features (script 03c)             4-cutoff multi-window stack (script 07)
     |                                                 |
     +-------------- AR(p) per-customer ----------------+
     |                  forecast feature
     v                  (script 25)
                              |
     +------------------------+---------------------+
     |                        |                     |
     v                        v                     v
 v2 trio (3 GBMs)       MW trio (3 GBMs)       MW MLP (no AR(p))
 [L7arp, L8arp,         [L14arp, L16arp,       [L18]
  L10arp]                L17arp]
     |                        |                     |
     +------------------------+---------------------+
                              |
                              v
                    E111 ensemble (this notebook)
```

## Reproducibility guarantees

- All seeds are fixed (`SEED = 42` and seed-bagged from 0..N-1)
- All library versions are pinned at the top of section 0
- Re-running any cell with these versions produces byte-identical outputs
  (verified end-to-end before publishing this notebook)
""")

# =============================================================================
# Section 0
# =============================================================================
md("""## 0. Setup

Library versions used to produce the result. Pin to these (or accept tiny
floating-point differences in some library combinations).
""")

code("""# Library versions used to produce the 12th-place submission
# If your versions differ, output may diverge slightly (especially in CatBoost
# and MLP whose internal multi-thread reductions can be order-dependent).
print("Pinned versions used:")
print("  Python:        3.11.13")
print("  LightGBM:      4.6.0")
print("  CatBoost:      1.2.10")
print("  XGBoost:       3.2.0")
print("  scikit-learn:  1.8.0")
print("  pandas:        3.0.2")
print("  numpy:         2.4.4")

import sys
print()
print(f"Your Python:    {sys.version.split()[0]}")
""")

code("""# Imports
from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

print("LightGBM:", lgb.__version__)
print("CatBoost:", __import__('catboost').__version__)
print("XGBoost: ", xgb.__version__)
""")

code("""# Paths and constants
# Auto-detect the project root by looking for Train.csv (works whether the
# notebook is run from the project root or from a notebooks/ subdirectory).
def _find_root() -> Path:
    here = Path.cwd()
    for candidate in (here, here.parent, here.parent.parent):
        if (candidate / "Train.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find Train.csv in cwd or parent. "
        "Run from the project directory containing Train.csv."
    )

ROOT = _find_root()
RAW_DIR = ROOT
ARTIFACTS = ROOT / "artifacts"
FEATURES_DIR = ARTIFACTS / "features"
MODELS_DIR = ARTIFACTS / "models"
SUBS_DIR = ARTIFACTS / "submissions"

for d in (FEATURES_DIR, MODELS_DIR, SUBS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
EXPECTED_TEST_ROWS = 3584

# Date constants — DO NOT CHANGE
TRAIN_TARGET_START = pd.Timestamp("2015-11-01")
TRAIN_TARGET_END   = pd.Timestamp("2016-01-31")
HISTORY_END        = pd.Timestamp("2015-10-31")  # last day visible in features
HOLDOUT_HISTORY_END = pd.Timestamp("2015-07-31")

print(f"Working directory: {ROOT}")
print(f"Artifacts will be written under: {ARTIFACTS.relative_to(ROOT)}/")
""")

code("""# Helper functions used throughout

def banner(t: str) -> None:
    \"\"\"Pretty-print section header.\"\"\"
    print(f"\\n{'=' * 70}\\n{t}\\n{'=' * 70}")


def slug(s: str) -> str:
    \"\"\"Sanitize column names for libraries (LightGBM/XGBoost) that mangle special chars.\"\"\"
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def rmsle(y_true, y_pred) -> float:
    \"\"\"Root Mean Squared Logarithmic Error — matches evaluate.py exactly.\"\"\"
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.any(y_pred < 0):
        raise ValueError("Predictions must be non-negative for RMSLE.")
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))
""")

# =============================================================================
# Section 1: Data loading
# =============================================================================
md("""## 1. Data loading

Five input files (all provided by the competition):

| File | Rows | Description |
|---|---|---|
| `Train.csv` | 8,360 | UniqueID + `next_3m_txn_count` label (Nov 2015 - Jan 2016) |
| `Test.csv` | 3,584 | UniqueID only (we predict their `next_3m_txn_count`) |
| `demographics_clean.parquet` | 11,944 | per-customer demographic attributes |
| `financials_features.parquet` | ~30k | per-customer × per-product × per-month financial records |
| `transactions_features.parquet` | ~18M | individual transaction rows for all 11,944 customers, 2012-12-25 → 2015-10-31 |

We never see Nov 2015 - Jan 2016 transactions; that's the target window.
""")

code("""# Load all data
banner("Loading raw data")

train_df = pd.read_csv(RAW_DIR / "Train.csv")
test_df = pd.read_csv(RAW_DIR / "Test.csv")
demo = pd.read_parquet(RAW_DIR / "demographics_clean.parquet")
fin = pd.read_parquet(RAW_DIR / "financials_features.parquet")
txn = pd.read_parquet(RAW_DIR / "transactions_features.parquet")

# Type fixes
txn["TransactionDate"] = pd.to_datetime(txn["TransactionDate"])
fin["RunDate"] = pd.to_datetime(fin["RunDate"])
demo["BirthDate"] = pd.to_datetime(demo["BirthDate"])
for df in (train_df, test_df, demo, fin, txn):
    df["UniqueID"] = df["UniqueID"].astype(str)

train_ids = train_df["UniqueID"].tolist()
test_ids = test_df["UniqueID"].tolist()
all_ids = train_ids + test_ids

print(f"  train: {len(train_df)} customers")
print(f"  test:  {len(test_df)} customers")
print(f"  demo:  {len(demo)} rows")
print(f"  fin:   {len(fin)} rows ({fin['Product'].nunique()} products)")
print(f"  txn:   {len(txn):,} rows, {txn['TransactionDate'].min().date()} → {txn['TransactionDate'].max().date()}")

# Sanity assertions — every customer ID we expect should be present
assert set(train_ids).isdisjoint(set(test_ids)), "train/test customer overlap"
assert set(all_ids).issubset(set(demo['UniqueID'])), "demo missing some customers"
assert set(all_ids).issubset(set(txn['UniqueID'])), "txn missing some customers"
print("\\n  ✓ all sanity checks passed")
""")

# =============================================================================
# Section 2: Phase 3 - v1 features
# =============================================================================
md("""## 2. Feature engineering — v1 base matrix

We build per-customer feature matrices at two cutoffs:

- **Synthetic cutoff 2015-07-31** → predicts Aug-Oct 2015 (used as held-out validation period because we *do* have raw transactions for those months)
- **Real cutoff 2015-10-31** → predicts Nov 2015 - Jan 2016 (the actual competition target)

Both matrices use **identical feature definitions**. The only difference is the
`history_end` parameter that bounds which transactions are visible.

### Why these specific feature groups

| Group | Why |
|---|---|
| `TXN-AGG` (counts/sums/means/std over 1m/2m/3m/6m/12m/all) | A customer's recent transaction frequency is the dominant signal — they are autocorrelated with future activity. Multiple windows let the tree pick the most informative horizon per customer. |
| `TXN-DC` (debit/credit splits) | Debit-heavy customers (purchasers) have different forward dynamics than credit-heavy (savers/income receivers). |
| `TXN-MONTHLY` (per-month counts last 12 months) | Captures seasonality and breaks ties between two customers with the same `txn_count_3m` — e.g., one trending up vs one trending down. |
| `TXN-DYN` (slopes, CV, active months, days since last) | Directly measures velocity and stability. A customer with high recent activity but accelerating slope is in a different state than one decelerating. |
| `TXN-BAL` (statement balance dynamics) | Balance trajectory is a leading indicator of future spending capacity. |
| `TXN-TYPE` (per transaction-type counts/amounts) | 13 transaction types have different temporal patterns (POS purchases vs scheduled debit orders). |
| `DEMO` (age + one-hot demographics + income) | Behavioral baseline scales with age, income, occupation. One-hot for non-numeric fields. |
| `FIN` (per-product NII/NIR + flags) | Customers with mortgages/investments transact differently than transactional-only. |
| `INT` (13 hand-crafted interactions, each with documented hypothesis) | Trees discover most interactions natively, but a few high-leverage ones (income × txn_count, debit_ratio × txn_count) are worth pre-computing. |

Identifier columns (UniqueID, AccountID, BirthDate, raw timestamps) are
**dropped before saving** to prevent the model from latching onto them.
""")

# Inline the feature builders from script 03 — keep them complete and runnable
code("""# === Phase 3 feature engineering functions ===
# These are the same functions used in scripts/03_features.py.
# They build per-customer aggregates with `history_end` as the cutoff date.

WINDOWS_DAYS = {"1m": 31, "2m": 62, "3m": 93, "6m": 186, "12m": 365}
RARE_CITY_THRESHOLD = 50

def build_txn_features(txn, customer_ids, history_end):
    \"\"\"All transaction-derived features (the bulk of the model's signal).\"\"\"
    txn = txn[txn["TransactionDate"] <= history_end].copy()
    txn["days_to_cutoff"] = (history_end - txn["TransactionDate"]).dt.days
    txn["abs_amount"] = txn["TransactionAmount"].abs()

    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")
    eps = 1e-9

    # All-time aggregates
    g_all = txn.groupby("UniqueID")
    feats["txn_count_all"] = g_all.size().reindex(feats.index, fill_value=0).astype(float)
    feats["txn_amount_sum_all"] = g_all["TransactionAmount"].sum().reindex(feats.index, fill_value=0)
    feats["txn_amount_mean_all"] = g_all["TransactionAmount"].mean().reindex(feats.index, fill_value=0)
    feats["txn_amount_std_all"] = g_all["TransactionAmount"].std().reindex(feats.index, fill_value=0)
    feats["txn_amount_median_all"] = g_all["TransactionAmount"].median().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_sum_all"] = g_all["abs_amount"].sum().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_mean_all"] = g_all["abs_amount"].mean().reindex(feats.index, fill_value=0)
    feats["txn_abs_amount_max_all"] = g_all["abs_amount"].max().reindex(feats.index, fill_value=0)

    # Windowed aggregates (1m/2m/3m/6m/12m)
    for wn, days in WINDOWS_DAYS.items():
        sub = txn[txn["days_to_cutoff"] <= days]
        sg = sub.groupby("UniqueID")
        feats[f"txn_count_{wn}"] = sg.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_sum_{wn}"] = sg["TransactionAmount"].sum().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_mean_{wn}"] = sg["TransactionAmount"].mean().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_std_{wn}"] = sg["TransactionAmount"].std().reindex(feats.index, fill_value=0)
        feats[f"txn_abs_amount_sum_{wn}"] = sg["abs_amount"].sum().reindex(feats.index, fill_value=0)

    # Debit/credit splits per window
    for label, sub in (("debit", txn[txn["IsDebitCredit"] == "D"]),
                       ("credit", txn[txn["IsDebitCredit"] == "C"])):
        sg_all = sub.groupby("UniqueID")
        feats[f"txn_count_{label}_all"] = sg_all.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_{label}_all"] = sg_all["abs_amount"].sum().reindex(feats.index, fill_value=0)
        for wn, days in WINDOWS_DAYS.items():
            sw = sub[sub["days_to_cutoff"] <= days]
            sgw = sw.groupby("UniqueID")
            feats[f"txn_count_{label}_{wn}"] = sgw.size().reindex(feats.index, fill_value=0).astype(float)
            feats[f"txn_amount_{label}_{wn}"] = sgw["abs_amount"].sum().reindex(feats.index, fill_value=0)
    # ratios
    for wn in list(WINDOWS_DAYS) + ["all"]:
        feats[f"debit_ratio_count_{wn}"] = feats[f"txn_count_debit_{wn}"] / (feats[f"txn_count_{wn}"] + eps)
        feats[f"debit_ratio_amount_{wn}"] = feats[f"txn_amount_debit_{wn}"] / (
            feats[f"txn_amount_debit_{wn}"] + feats[f"txn_amount_credit_{wn}"] + eps
        )

    # Per-month counts/amounts (last 12 calendar months)
    last_month = history_end.to_period("M")
    target_months = pd.period_range(end=last_month, periods=12, freq="M")
    txn["year_month"] = txn["TransactionDate"].dt.to_period("M")
    month_counts = (
        txn[txn["year_month"].isin(target_months)]
        .groupby(["UniqueID", "year_month"]).size().unstack(fill_value=0)
        .reindex(columns=target_months, fill_value=0).reindex(feats.index, fill_value=0)
    )
    for offset, period in enumerate(reversed(target_months), start=1):
        feats[f"txn_count_m{offset:02d}"] = month_counts[period].astype(float)
    month_amounts = (
        txn[txn["year_month"].isin(target_months)]
        .groupby(["UniqueID", "year_month"])["abs_amount"].sum().unstack(fill_value=0)
        .reindex(columns=target_months, fill_value=0).reindex(feats.index, fill_value=0)
    )
    for offset, period in enumerate(reversed(target_months), start=1):
        feats[f"txn_abs_amount_m{offset:02d}"] = month_amounts[period].astype(float)

    # Trend slopes (least-squares over per-month counts, oldest→newest direction)
    def slope_of_rows(values):
        rev = values[:, ::-1].astype(float)
        x = np.arange(rev.shape[1], dtype=float)
        x_dev = x - x.mean()
        denom = (x_dev**2).sum()
        y_dev = rev - rev.mean(axis=1, keepdims=True)
        return (y_dev * x_dev).sum(axis=1) / denom

    for wnd in (3, 6, 12):
        cols = [f"txn_count_m{i:02d}" for i in range(1, wnd + 1)]
        feats[f"txn_count_slope_{wnd}m"] = slope_of_rows(feats[cols].to_numpy())

    monthly_12 = feats[[f"txn_count_m{i:02d}" for i in range(1, 13)]].to_numpy()
    feats["txn_count_cv_12m"] = monthly_12.std(axis=1) / (monthly_12.mean(axis=1) + eps)
    feats["txn_active_months_12m"] = (monthly_12 > 0).sum(axis=1).astype(float)
    feats["txn_active_months_6m"] = (
        (feats[[f"txn_count_m{i:02d}" for i in range(1, 7)]].to_numpy() > 0).sum(axis=1).astype(float)
    )
    feats["txn_active_months_3m"] = (
        (feats[[f"txn_count_m{i:02d}" for i in range(1, 4)]].to_numpy() > 0).sum(axis=1).astype(float)
    )

    # Days since first/last txn + tenure
    last_txn = g_all["TransactionDate"].max().reindex(feats.index)
    first_txn = g_all["TransactionDate"].min().reindex(feats.index)
    feats["days_since_last_txn"] = (history_end - last_txn).dt.days.fillna(9999).astype(float)
    feats["days_since_first_txn"] = (history_end - first_txn).dt.days.fillna(0).astype(float)
    feats["customer_tenure_months"] = feats["days_since_first_txn"] / 30.44

    # Statement-balance dynamics
    feats["bal_mean_all"] = g_all["StatementBalance"].mean().reindex(feats.index, fill_value=0)
    feats["bal_std_all"] = g_all["StatementBalance"].std().reindex(feats.index, fill_value=0)
    feats["bal_max_all"] = g_all["StatementBalance"].max().reindex(feats.index, fill_value=0)
    feats["bal_min_all"] = g_all["StatementBalance"].min().reindex(feats.index, fill_value=0)
    last_balance = (
        txn.sort_values(["UniqueID", "TransactionDate"]).drop_duplicates("UniqueID", keep="last")
        .set_index("UniqueID")["StatementBalance"]
    )
    feats["bal_last"] = last_balance.reindex(feats.index, fill_value=0)
    feats["bal_range_all"] = feats["bal_max_all"] - feats["bal_min_all"]

    # Per-transaction-type counts and amounts
    txn_types = sorted(txn["TransactionTypeDescription"].dropna().unique().tolist())
    for ttype in txn_types:
        s = (ttype.lower().replace(" & ", "_").replace(" ", "_")
             .replace("(", "").replace(")", "").replace("-", "_").replace("/", "_"))
        sub = txn[txn["TransactionTypeDescription"] == ttype]
        feats[f"type_{s}_count_all"] = sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"type_{s}_amount_all"] = sub.groupby("UniqueID")["abs_amount"].sum().reindex(feats.index, fill_value=0)
        for wn in ("3m", "6m"):
            sw = sub[sub["days_to_cutoff"] <= WINDOWS_DAYS[wn]]
            feats[f"type_{s}_count_{wn}"] = sw.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)

    # Type entropy: how diverse is this customer's transaction mix
    type_count_cols = [c for c in feats.columns if c.startswith("type_") and c.endswith("_count_all")]
    type_counts = feats[type_count_cols].to_numpy()
    type_totals = type_counts.sum(axis=1, keepdims=True)
    type_probs = np.divide(type_counts, np.maximum(type_totals, eps), where=type_totals > 0)
    type_probs = np.where(type_probs > 0, type_probs, eps)
    feats["txn_type_entropy_all"] = -(type_probs * np.log(type_probs)).sum(axis=1)

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feats.reset_index()


def build_demo_features(demo, customer_ids, history_end):
    \"\"\"Demographics: age (capped) + one-hot encodings + income features.\"\"\"
    d = demo.set_index("UniqueID").reindex(customer_ids).reset_index()

    # Age — capped + implausibility flag (some BirthDates are clearly bad)
    age_raw = (history_end - d["BirthDate"]).dt.days / 365.25
    d["birthdate_implausible"] = ((age_raw < 16) | (age_raw > 100)).astype(float)
    d["age_capped"] = age_raw.clip(lower=16, upper=100).fillna(45.0)

    # AnnualGrossIncome — log-transform + missing flag (missing is informative here)
    d["income_missing"] = d["AnnualGrossIncome"].isna().astype(float)
    d["income_log"] = np.log1p(d["AnnualGrossIncome"].fillna(0.0))
    d["income_raw"] = d["AnnualGrossIncome"].fillna(0.0)

    # Rare-city bucketing (avoid one-hot explosion of cities with <50 customers)
    city_counts = d["ResidentialCityName"].value_counts()
    rare_cities = set(city_counts[city_counts < RARE_CITY_THRESHOLD].index)
    d["city_bucketed"] = d["ResidentialCityName"].where(
        ~d["ResidentialCityName"].isin(rare_cities), "OTHER"
    ).fillna("MISSING")

    # One-hot the categoricals
    onehot_cols = [
        "Gender", "IncomeCategory", "CustomerStatus", "ClientType", "MaritalStatus",
        "OccupationCategory", "IndustryCategory", "CustomerBankingType",
        "CustomerOnboardingChannel", "CountryCodeNationality", "LowIncomeFlag",
        "CertificationTypeDescription", "ContactPreference", "city_bucketed",
    ]
    for c in onehot_cols:
        d[c] = d[c].fillna("MISSING").astype(str)
    one_hot = pd.get_dummies(d[onehot_cols], prefix=onehot_cols, dummy_na=False, dtype=float)

    numeric_demo = d[["UniqueID", "age_capped", "birthdate_implausible",
                      "income_log", "income_raw", "income_missing"]].copy()
    out = pd.concat([numeric_demo.set_index("UniqueID"),
                     one_hot.set_index(d["UniqueID"])], axis=1)
    out.index.name = "UniqueID"
    return out.reset_index()


def build_fin_features(fin, customer_ids, history_end):
    \"\"\"Per-product NII/NIR aggregates + has_product flags.\"\"\"
    f = fin[fin["RunDate"] <= history_end].copy()
    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")

    fin_customers = set(f["UniqueID"].unique())
    feats["has_financials"] = feats.index.map(lambda x: float(x in fin_customers))

    for product in ("Transactional", "Investments", "Mortgages"):
        s = product.lower()
        sub = f[f["Product"] == product]
        feats[f"has_{s}"] = (
            (sub.groupby("UniqueID").size() > 0).reindex(feats.index, fill_value=False).astype(float)
        )
        sg = sub.groupby("UniqueID")
        feats[f"fin_{s}_nii_mean"] = sg["NetInterestIncome"].mean().reindex(feats.index, fill_value=0)
        feats[f"fin_{s}_nii_sum"] = sg["NetInterestIncome"].sum().reindex(feats.index, fill_value=0)
        feats[f"fin_{s}_nii_std"] = sg["NetInterestIncome"].std().reindex(feats.index, fill_value=0)
        feats[f"fin_{s}_nir_mean"] = sg["NetInterestRevenue"].mean().reindex(feats.index, fill_value=0)
        feats[f"fin_{s}_nir_sum"] = sg["NetInterestRevenue"].sum().reindex(feats.index, fill_value=0)
        feats[f"fin_{s}_records"] = sg.size().reindex(feats.index, fill_value=0).astype(float)

    f_with_acct = f.dropna(subset=["AccountID"])
    feats["fin_distinct_accounts"] = (
        f_with_acct.groupby("UniqueID")["AccountID"].nunique().reindex(feats.index, fill_value=0).astype(float)
    )
    f_sorted = f.sort_values(["UniqueID", "RunDate"]).drop_duplicates("UniqueID", keep="last")
    feats["fin_last_nii"] = f_sorted.set_index("UniqueID")["NetInterestIncome"].reindex(feats.index, fill_value=0)
    feats["fin_last_nir"] = f_sorted.set_index("UniqueID")["NetInterestRevenue"].reindex(feats.index, fill_value=0)

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feats.reset_index()


def build_interactions(features):
    \"\"\"13 hand-crafted interactions, each with a documented hypothesis.

    Trees can discover most interactions natively, but pre-computing a few
    high-leverage ones (income × frequency, balance/amount, slope × count)
    gives the trees easy splits and slightly improves stability.
    \"\"\"
    f = features.set_index("UniqueID").copy()
    out = pd.DataFrame(index=f.index)
    eps = 1e-9

    # H1: high-income customers' baseline frequency scales differently from low-income
    out["int_income_x_count3m"]   = f["income_log"] * f["txn_count_3m"]
    out["int_income_x_count12m"]  = f["income_log"] * f["txn_count_12m"]
    # H2: age × activity (older customers have different patterns at same activity)
    out["int_age_x_count3m"]      = f["age_capped"] * f["txn_count_3m"]
    # H3: mortgage customers have higher baseline activity
    if "has_mortgages" in f.columns:
        out["int_mortgage_x_count3m"] = f["has_mortgages"] * f["txn_count_3m"]
    # H4: low-income flag × activity
    low_inc_cols = [c for c in f.columns if c.startswith("LowIncomeFlag_") and "Y" in c.upper()]
    if low_inc_cols:
        low_inc = f[low_inc_cols].sum(axis=1).clip(0, 1)
        out["int_lowincome_x_count3m"]  = low_inc * f["txn_count_3m"]
        out["int_lowincome_x_amount3m"] = low_inc * f["txn_amount_sum_3m"]
    # H5: debit-heavy customers have different forward dynamics
    out["int_debitratio_x_count3m"] = f["debit_ratio_count_3m"] * f["txn_count_3m"]
    # H6: balance-to-amount ratio captures liquidity / spending capacity
    out["int_bal_to_amount3m"] = f["bal_mean_all"] / (f["txn_abs_amount_sum_3m"] + eps)
    # H7: trend × recent activity (accelerating customers behave differently)
    out["int_slope6m_x_count3m"] = f["txn_count_slope_6m"] * f["txn_count_3m"]
    # H8: tenure × recent activity (long-tenured may be more stable)
    out["int_tenure_x_count3m"] = f["customer_tenure_months"] * f["txn_count_3m"]
    # H9: type entropy × volume (diverse-mix high-volume vs concentrated)
    out["int_entropy_x_count3m"] = f["txn_type_entropy_all"] * f["txn_count_3m"]
    # H10: age × tenure (lifecycle effect)
    out["int_age_x_tenure"] = f["age_capped"] * f["customer_tenure_months"]
    # H11: income × abs_amount (high earners do larger transactions)
    out["int_income_x_amountmean"] = f["income_log"] * f["txn_abs_amount_mean_all"]
    # H12: count1m vs count3m — recency vs steady-state ratio
    out["int_recency_ratio_1m_3m"] = f["txn_count_1m"] / (f["txn_count_3m"] / 3.0 + eps)
    # H13: count3m vs count12m — short-term vs long-term ratio
    out["int_freq_ratio_3m_12m"] = f["txn_count_3m"] / (f["txn_count_12m"] / 4.0 + eps)

    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.reset_index()


def build_full_matrix(txn, demo, fin, customer_ids, history_end, label):
    banner(f"Building {label} (cutoff={history_end.date()})")
    txn_feats = build_txn_features(txn, customer_ids, history_end)
    demo_feats = build_demo_features(demo, customer_ids, history_end)
    fin_feats = build_fin_features(fin, customer_ids, history_end)
    feats = txn_feats.merge(demo_feats, on="UniqueID", how="left").merge(fin_feats, on="UniqueID", how="left")
    interactions = build_interactions(feats)
    feats = feats.merge(interactions, on="UniqueID", how="left")
    drop_cols = [c for c in ["AccountID", "BirthDate"] if c in feats.columns]
    if drop_cols:
        feats = feats.drop(columns=drop_cols)
    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # downcast everything to float64 for sklearn consistency
    for c in feats.columns:
        if c == "UniqueID":
            continue
        feats[c] = feats[c].astype(np.float64)
    print(f"  shape: {feats.shape}  ({feats.shape[1]-1} features)")
    return feats
""")

code("""# Build the v1 feature matrices at both cutoffs (~3-5 minutes each)
synth_path = FEATURES_DIR / "synthetic_features.parquet"
real_path = FEATURES_DIR / "real_features.parquet"

if synth_path.exists() and real_path.exists():
    print("v1 features already built — skipping. Delete the .parquet files to force rebuild.")
    synth_v1 = pd.read_parquet(synth_path)
    real_v1 = pd.read_parquet(real_path)
else:
    synth_v1 = build_full_matrix(txn, demo, fin, all_ids,
                                  pd.Timestamp("2015-07-31"),
                                  "synthetic v1 (cutoff 2015-07-31)")
    real_v1 = build_full_matrix(txn, demo, fin, all_ids,
                                 pd.Timestamp("2015-10-31"),
                                 "real v1 (cutoff 2015-10-31)")
    synth_v1.to_parquet(synth_path)
    real_v1.to_parquet(real_path)

print(f"\\n  synthetic v1: {synth_v1.shape}")
print(f"  real v1:      {real_v1.shape}")
""")

# =============================================================================
# Section 3: Phase 3c - v2 enrichment
# =============================================================================
md("""## 3. Feature engineering — v2 enrichment

The v1 matrix had 397 features. The v2 enrichment adds 66 more focused on
**fine-grained recency and behavioral mix**:

| Group | Why |
|---|---|
| `BATCH-*` (8 batch types × counts/amounts × all/3m/6m) | `TransactionBatchDescription` distinguishes scheduled debit-orders from POS purchases. These have different forward predictability. |
| `WEEKLY` (per-week counts last 1/2/4/8/12/26 weeks) | Captures sub-monthly recency. The 1-week window is the strongest predictor of the next week, then decays. |
| `REVERSAL` (reversal type counts) | Customers who frequently reverse transactions (chargebacks, returns) have different dynamics. |
| `ACTIVITY` (active days per 1m/3m/6m/12m) | Two customers with the same `txn_count_3m` differ if one transacts on 30 days vs 5 days. |
| `RECENCY-RATIO` (1m count vs 12m monthly average) | Detects acceleration/deceleration that the slope feature misses. |
| `CONCENTRATION` (dominant type proportion) | A customer doing 90% one transaction type vs evenly distributed has different forward behavior. |

**Key insight from earlier experiments:** we tried a v3 enrichment with 54
more "shape" features (skew, kurtosis, hand-crafted 3-way interactions) and
**every model got worse**. The lesson: more features ≠ better. v2 is at the
sweet spot for this dataset.
""")

code("""# === Phase 3c enrichment ===

def build_enrichment(txn, customer_ids, history_end):
    \"\"\"v2 enrichment: batch types, weekly recency, reversals, active days, ratios.\"\"\"
    txn = txn[txn["TransactionDate"] <= history_end].copy()
    txn["abs_amount"] = txn["TransactionAmount"].abs()
    txn["days_to_cutoff"] = (history_end - txn["TransactionDate"]).dt.days

    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")
    eps = 1e-9

    # TransactionBatchDescription (8 batch types)
    batch_types = sorted(txn["TransactionBatchDescription"].dropna().unique().tolist())
    for btype in batch_types:
        s = (btype.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
             .replace("(", "").replace(")", ""))
        sub = txn[txn["TransactionBatchDescription"] == btype]
        feats[f"batch_{s}_count_all"] = sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"batch_{s}_amount_all"] = sub.groupby("UniqueID")["abs_amount"].sum().reindex(feats.index, fill_value=0)
        for wn, days in [("3m", 93), ("6m", 186)]:
            sw = sub[sub["days_to_cutoff"] <= days]
            feats[f"batch_{s}_count_{wn}"] = sw.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)

    # Per-week counts/amounts (1/2/4/8/12/26 weeks back)
    for label_n, days in [(1, 7), (2, 14), (4, 28), (8, 56), (12, 84), (26, 182)]:
        sub = txn[txn["days_to_cutoff"] <= days]
        sg = sub.groupby("UniqueID")
        feats[f"txn_count_w{label_n:02d}"] = sg.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_w{label_n:02d}"] = sg["abs_amount"].sum().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_mean_w{label_n:02d}"] = sg["abs_amount"].mean().reindex(feats.index, fill_value=0)

    # Reversal stats
    for rtype in sorted(txn["ReversalTypeDescription"].dropna().unique().tolist()):
        s = str(rtype).lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        sub = txn[txn["ReversalTypeDescription"] == rtype]
        feats[f"reversal_{s}_count_all"] = sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"reversal_{s}_count_3m"] = (
            sub[sub["days_to_cutoff"] <= 93].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )

    # Active days per recent month
    txn_with_date = txn[["UniqueID", "TransactionDate", "days_to_cutoff"]].copy()
    txn_with_date["date_only"] = txn_with_date["TransactionDate"].dt.date
    for wn, days in [("1m", 31), ("3m", 93), ("6m", 186), ("12m", 365)]:
        sub = txn_with_date[txn_with_date["days_to_cutoff"] <= days]
        feats[f"active_days_{wn}"] = (
            sub.groupby("UniqueID")["date_only"].nunique().reindex(feats.index, fill_value=0).astype(float)
        )

    # Recency vs typical ratios (recent activity vs 12-month-monthly-average baseline)
    txn_count_12m = txn[txn["days_to_cutoff"] <= 365].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    txn_count_1m = txn[txn["days_to_cutoff"] <= 31].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    txn_count_3m = txn[txn["days_to_cutoff"] <= 93].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    monthly_typical = txn_count_12m / 12.0
    feats["recency_vs_typical_1m"] = txn_count_1m / (monthly_typical + eps)
    feats["recency_vs_typical_3m"] = (txn_count_3m / 3.0) / (monthly_typical + eps)

    # Concentration: dominant + second-most type proportions
    type_counts = (txn.groupby(["UniqueID", "TransactionTypeDescription"])
                   .size().unstack(fill_value=0))
    type_counts = type_counts.reindex(feats.index, fill_value=0).astype(float)
    total_per_customer = type_counts.sum(axis=1) + eps
    feats["dominant_type_proportion"] = type_counts.max(axis=1) / total_per_customer
    feats["second_type_proportion"] = (
        type_counts.apply(lambda r: r.nlargest(2).iloc[1] if len(r) >= 2 else 0.0, axis=1)
    ) / total_per_customer

    # Last-week / last-4-weeks concentration
    feats["last_week_concentration"] = feats["txn_count_w01"] / (feats["txn_count_w04"] + eps)
    feats["last_4w_vs_3m"] = feats["txn_count_w04"] / (txn_count_3m + eps)

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feats.reset_index()
""")

code("""# Build v2 by enriching the v1 matrices
synth_v2_path = FEATURES_DIR / "synthetic_features_v2.parquet"
real_v2_path = FEATURES_DIR / "real_features_v2.parquet"

if synth_v2_path.exists() and real_v2_path.exists():
    print("v2 features already built — skipping.")
    synth_v2 = pd.read_parquet(synth_v2_path)
    real_v2 = pd.read_parquet(real_v2_path)
else:
    for cutoff_label, cutoff, base_df, out_path in [
        ("synthetic", pd.Timestamp("2015-07-31"), synth_v1, synth_v2_path),
        ("real",      pd.Timestamp("2015-10-31"), real_v1,  real_v2_path),
    ]:
        banner(f"Enriching {cutoff_label} (cutoff {cutoff.date()})")
        new_feats = build_enrichment(txn, all_ids, cutoff)
        merged = base_df.merge(new_feats, on="UniqueID", how="left")
        for c in merged.columns:
            if c == "UniqueID":
                continue
            merged[c] = merged[c].astype(np.float64).fillna(0.0)
        merged.to_parquet(out_path)
        print(f"  → {out_path.name} shape={merged.shape}")
    synth_v2 = pd.read_parquet(synth_v2_path)
    real_v2 = pd.read_parquet(real_v2_path)

print(f"\\n  synthetic v2: {synth_v2.shape}  ({synth_v2.shape[1]-1} features)")
print(f"  real v2:      {real_v2.shape}  ({real_v2.shape[1]-1} features)")
""")

# =============================================================================
# Section 4: Multi-window stack
# =============================================================================
md("""## 4. Multi-window stack — train across 4 historical 3-month windows

The single-cutoff approach trains the model to predict `next_3m_txn_count`
*from features ending 2015-10-31 only*. This means it learns one specific
mapping from features → 3-month-future.

The **multi-window approach** stacks training data from 4 different cutoffs:

| Cutoff | Target window | Source |
|---|---|---|
| 2015-01-31 | Feb-Apr 2015 | computed from raw txn |
| 2015-04-30 | May-Jul 2015 | computed from raw txn |
| 2015-07-31 | Aug-Oct 2015 | computed from raw txn |
| 2015-10-31 | Nov 2015 - Jan 2016 | from `Train.csv` (only 8,360 train customers have these labels) |

The stacked dataset has ~42k rows. The model now learns a *more general*
mapping: "given features ending at any cutoff, predict the next 3 months."

This gives the model more training data AND breaks the strong correlation
between same-architecture models — a multi-window LGBM is at Pearson ~0.98
with a single-cutoff LGBM, vs ~0.997 within the single-cutoff family. That
decorrelation is what makes the ensemble work.

**Two extra features (`cutoff_month`, `cutoff_year`)** are added so the
model can learn target-window seasonality (e.g., the Nov-Jan holiday surge).

**Filter:** customers with `customer_tenure_months == 0` (no history at the
cutoff) are dropped from training rows — they have no signal and would
mislead the model. Test rows are NOT filtered.
""")

code("""# === Multi-window stack build ===

def compute_3m_target(txn, customer_ids, start, end):
    \"\"\"Synthetic 3-month-forward target = txn count in [start, end].\"\"\"
    sub = txn[(txn["TransactionDate"] >= start) & (txn["TransactionDate"] <= end)]
    cnt = sub.groupby("UniqueID").size().rename("next_3m_txn_count")
    out = pd.DataFrame({"UniqueID": list(customer_ids)})
    out = out.merge(cnt, on="UniqueID", how="left")
    out["next_3m_txn_count"] = out["next_3m_txn_count"].fillna(0).astype(int)
    return out


def add_cutoff_features(feats, cutoff):
    feats = feats.copy()
    feats["cutoff_month"] = float(cutoff.month)
    feats["cutoff_year"] = float(cutoff.year)
    return feats


WINDOWS = [
    ("2015_01", pd.Timestamp("2015-01-31")),
    ("2015_04", pd.Timestamp("2015-04-30")),
    ("2015_07", pd.Timestamp("2015-07-31")),  # already cached as synthetic_v2
    ("2015_10", pd.Timestamp("2015-10-31")),  # already cached as real_v2
]
""")

code("""# Build features at all 4 cutoffs (2015_07 and 2015_10 reuse v2 caches above)
mw_train_path = FEATURES_DIR / "multiwindow_train_v2.parquet"
mw_test_path = FEATURES_DIR / "multiwindow_test_v2.parquet"

if mw_train_path.exists() and mw_test_path.exists():
    print("Multi-window already built — skipping.")
    mw_train = pd.read_parquet(mw_train_path)
    mw_test = pd.read_parquet(mw_test_path)
else:
    per_window_feats = {}
    for label, cutoff in WINDOWS:
        cache_path = FEATURES_DIR / f"features_v2_{label}.parquet"
        if label == "2015_07":
            per_window_feats[label] = synth_v2
        elif label == "2015_10":
            per_window_feats[label] = real_v2
        elif cache_path.exists():
            per_window_feats[label] = pd.read_parquet(cache_path)
            print(f"  [{label}] loaded cached")
        else:
            v1 = build_full_matrix(txn, demo, fin, all_ids, cutoff,
                                    f"v1 cutoff {cutoff.date()}")
            enrich = build_enrichment(txn, all_ids, cutoff)
            feats = v1.merge(enrich, on="UniqueID", how="left")
            for c in feats.columns:
                if c == "UniqueID":
                    continue
                feats[c] = feats[c].astype(np.float64).fillna(0.0)
            feats.to_parquet(cache_path)
            per_window_feats[label] = feats

    # Align all 4 windows to the 2015_10 schema (drop extras, fill missing with 0)
    ref_cols = list(per_window_feats["2015_10"].columns)
    for label, df in per_window_feats.items():
        missing = [c for c in ref_cols if c not in df.columns]
        extra = [c for c in df.columns if c not in ref_cols]
        for c in missing:
            df[c] = 0.0
        if extra:
            df = df.drop(columns=extra)
        per_window_feats[label] = df[ref_cols]

    # Build targets and stack
    target_windows = {
        "2015_01": (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-04-30")),
        "2015_04": (pd.Timestamp("2015-05-01"), pd.Timestamp("2015-07-31")),
        "2015_07": (pd.Timestamp("2015-08-01"), pd.Timestamp("2015-10-31")),
    }
    train_id_set = set(train_ids)
    stacked = []
    for label, cutoff in WINDOWS:
        feats = per_window_feats[label]
        if label == "2015_10":
            tgt = train_df[["UniqueID", "next_3m_txn_count"]].copy()
            window = feats[feats["UniqueID"].isin(train_id_set)].merge(tgt, on="UniqueID", how="inner")
        else:
            start, end = target_windows[label]
            tgt = compute_3m_target(txn, all_ids, start, end)
            window = feats.merge(tgt, on="UniqueID", how="inner")
        window = add_cutoff_features(window, cutoff)
        window["window_label"] = label
        # Filter zero-history training rows (no signal)
        window = window[window["customer_tenure_months"] > 0].copy()
        stacked.append(window)

    mw_train = pd.concat(stacked, ignore_index=True)

    # Test set: real cutoff features for the 3,584 test customers
    real_feats = per_window_feats["2015_10"]
    mw_test = real_feats[real_feats["UniqueID"].isin(test_ids)].copy()
    mw_test = mw_test.set_index("UniqueID").reindex(test_ids).reset_index()
    mw_test = add_cutoff_features(mw_test, pd.Timestamp("2015-10-31"))

    # Persist
    for df in (mw_train, mw_test):
        for c in df.columns:
            if c in ("UniqueID", "window_label"):
                continue
            df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)
    mw_train.to_parquet(mw_train_path)
    mw_test.to_parquet(mw_test_path)

print(f"\\n  multi-window train: {mw_train.shape}")
print(f"  multi-window test:  {mw_test.shape}")
print(f"  rows per cutoff:")
print(mw_train.groupby('window_label').size())
""")

# =============================================================================
# Section 5: AR(p) feature
# =============================================================================
md("""## 5. AR(p) prediction as a feature — the asymmetric bet that won

This is the one feature that lifted us from LB ~0.378 to LB 0.37797 (12th place).

### What it is

For each (customer, cutoff) pair, fit an OLS autoregression with lags 1, 2,
3, and 12 months on the customer's monthly transaction count history up to
that cutoff. Forecast the next 3 months recursively (use predicted month-1
to predict month-2, etc.). Sum the 3 forecasts. Call that `arp_pred`.

Add `arp_pred` as a feature column to the v2 and multi-window matrices.

### Why this works (the asymmetric-bet argument)

We had previously tested AR(p) as a *standalone model* and as a low-weight
ensemble member (5%, 10%). Both lost on the leaderboard — even though AR(p)
predictions had Pearson 0.89 with the GBM ensemble (the most decorrelated
model we'd ever found), its standalone RMSLE was so weak (0.636) that
*any* weight added bias faster than decorrelation helped.

But as a **feature** (not as an ensemble member), the bias problem
disappears. The GBM uses `arp_pred` only where its trees decide a split is
helpful — and ignores it elsewhere. So the *worst case* is "GBMs ignore the
feature, ensemble ≈ E27 (the previous best)." The *best case* is real
incremental gain.

### Why GBMs can't derive this themselves

The v2 features include monthly counts (`txn_count_m01`...`m12`) and trend
slopes. In principle a GBM could learn an AR-like recursive forecast from
these inputs alone. In practice, trees split axis-aligned on individual
features and can't easily express *recursive* extrapolation.

Computing AR(p) explicitly and handing it to the tree as one number is
cheap (a few seconds per cutoff) and gives the tree access to a functional
form it can't construct internally.

### What didn't work

- **MLP with `arp_pred`** (we tested this — submission `E112_full7_arp`).
  MLPs are sensitive to redundant inputs in a way trees aren't (their loss
  landscape changes with every added feature). The MLP-with-AR(p) version
  hurt the ensemble (LB 0.37860 vs E111's 0.37797). So **only the 6 GBMs
  get `arp_pred`; the MLP stays without it.**
""")

code("""# === AR(p) per-customer forecast at 4 cutoffs ===

LAGS = [1, 2, 3, 12]
MAX_LAG = max(LAGS)
MIN_FIT_OBS = MAX_LAG + 3
TARGET_LEN = 3

CUTOFFS_AR = [
    pd.Timestamp("2015-01-31"),
    pd.Timestamp("2015-04-30"),
    pd.Timestamp("2015-07-31"),
    pd.Timestamp("2015-10-31"),
]


def build_monthly_counts(txn, customer_ids, cutoff):
    \"\"\"Per-customer monthly txn counts up to and including cutoff month.\"\"\"
    sub = txn[txn["TransactionDate"] <= cutoff].copy()
    sub["year_month"] = sub["TransactionDate"].dt.to_period("M")
    cnt = sub.groupby(["UniqueID", "year_month"]).size().unstack(fill_value=0)
    if len(cnt.columns) == 0:
        return np.zeros((len(customer_ids), 1), dtype=np.float64)
    all_months = pd.period_range(start=cnt.columns.min(),
                                  end=cutoff.to_period("M"), freq="M")
    cnt = cnt.reindex(columns=all_months, fill_value=0)
    cnt = cnt.reindex(index=customer_ids, fill_value=0).astype(float)
    return cnt.to_numpy()


def fit_predict_one(history):
    \"\"\"OLS lags=[1,2,3,12], 3-step recursive forecast, summed. Returns scalar.\"\"\"
    n = len(history)
    if n < MIN_FIT_OBS or history.sum() == 0:
        return float(history[-3:].sum())
    n_train = n - MAX_LAG
    if n_train < len(LAGS) + 1:
        return float(history[-3:].sum())

    # Design matrix: rows = months from MAX_LAG to n-1, cols = [intercept, lag1, lag2, lag3, lag12]
    X = np.zeros((n_train, len(LAGS) + 1), dtype=np.float64)
    X[:, 0] = 1.0
    y = history[MAX_LAG:]
    for j, lag in enumerate(LAGS):
        X[:, j + 1] = history[MAX_LAG - lag : MAX_LAG - lag + n_train]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    # Recursive 3-step forecast
    extended = np.concatenate([history, np.zeros(TARGET_LEN, dtype=np.float64)])
    for t in range(TARGET_LEN):
        idx = n + t
        feat = np.array([1.0] + [extended[idx - lag] for lag in LAGS], dtype=np.float64)
        pred = float(np.dot(feat, beta))
        # Clip: non-negative, ceiling at 2× historical max (sanity)
        hist_max = history.max() if history.max() > 0 else 1.0
        pred = max(0.0, min(pred, 2.0 * hist_max))
        extended[idx] = pred
    return max(0.0, float(extended[n : n + TARGET_LEN].sum()))
""")

code("""# Compute AR(p) at all 4 cutoffs
arp_path = FEATURES_DIR / "arp_features.parquet"

if arp_path.exists():
    print("AR(p) features already built — loading.")
    arp_features = pd.read_parquet(arp_path)
else:
    rows = []
    for cutoff in CUTOFFS_AR:
        banner(f"AR(p) cutoff {cutoff.date()}")
        monthly = build_monthly_counts(txn, all_ids, cutoff)
        forecasts = np.zeros(len(all_ids), dtype=np.float64)
        for i in range(len(all_ids)):
            forecasts[i] = fit_predict_one(monthly[i])
        print(f"  forecast: mean={forecasts.mean():.2f}  median={np.median(forecasts):.2f}  max={forecasts.max():.2f}")
        rows.append(pd.DataFrame({
            "UniqueID": all_ids,
            "cutoff_year": cutoff.year,
            "cutoff_month": cutoff.month,
            "arp_pred": forecasts,
        }))
    arp_features = pd.concat(rows, ignore_index=True)
    arp_features["UniqueID"] = arp_features["UniqueID"].astype(str)
    arp_features["cutoff_year"] = arp_features["cutoff_year"].astype(np.int64)
    arp_features["cutoff_month"] = arp_features["cutoff_month"].astype(np.int64)
    arp_features.to_parquet(arp_path)

print(f"\\n  arp_features: {arp_features.shape}  ({len(CUTOFFS_AR)} cutoffs × {len(all_ids)} customers)")
""")

# =============================================================================
# Section 6: Train base models
# =============================================================================
md("""## 6. Train the 7 base models

We train 6 GBMs (3 architectures × 2 datasets) and 1 MLP. The pattern for
each GBM is the same:

1. **Sentinel split** — random 80/20 of training data (or hold out the
   2015-10 cutoff for multi-window models). Find optimal `best_iter` with
   early stopping.
2. **Multi-seed bagging** — refit on FULL training data with `best_iter * 1.05`
   across 5-7 different seeds. Average test predictions.

Why this recipe (and not 5-fold CV with averaging):
- We tested 5-fold CV — it lost ~0.01 LB vs multi-seed full-train. **More
  training data > better validation signal** on this dataset.
- The val signal from the 80/20 split is noisy (~0.005-0.01 vs LB), so we
  treat it as a sanity check, not a tuning target.

### Why these 3 GBM architectures (LGBM, CatBoost, XGBoost)

Each has a different tree-growth strategy:
- **LightGBM** uses leaf-wise growth (greedily splits whichever leaf reduces
  loss most). Tends to find sharp non-linearities.
- **CatBoost** uses oblivious (symmetric) trees — every leaf at the same
  depth uses the same split feature. More regularized.
- **XGBoost** uses level-wise growth with histograms — closer to traditional
  GBM. Different bias-variance profile.

Within the same library, hyperparameter changes barely decorrelate (we
tested deep+fast, shallow+slow, DART — all 0.997+ correlated). But
**different libraries** give us 0.97-0.99 cross-correlation, which is
enough for the ensemble to extract a few basis points.
""")

code("""# === Shared training utilities ===

def merge_arp_v2(real_v2_df, arp_df, cutoff_month=10, cutoff_year=2015):
    \"\"\"Add arp_pred column to a v2 feature matrix.\"\"\"
    arp_at_cutoff = arp_df[
        (arp_df["cutoff_year"] == cutoff_year) & (arp_df["cutoff_month"] == cutoff_month)
    ][["UniqueID", "arp_pred"]].copy()
    out = real_v2_df.merge(arp_at_cutoff, on="UniqueID", how="left")
    n_missing = out["arp_pred"].isna().sum()
    if n_missing > 0:
        out["arp_pred"] = out["arp_pred"].fillna(arp_df["arp_pred"].median())
    return out


def merge_arp_mw(mw_df, arp_df):
    \"\"\"Add arp_pred to multi-window data, matched on (UniqueID, cutoff).\"\"\"
    mw_df = mw_df.copy()
    mw_df["UniqueID"] = mw_df["UniqueID"].astype(str)
    mw_df["cutoff_year"] = mw_df["cutoff_year"].astype(np.int64)
    mw_df["cutoff_month"] = mw_df["cutoff_month"].astype(np.int64)
    arp_df = arp_df.copy()
    arp_df["UniqueID"] = arp_df["UniqueID"].astype(str)
    out = mw_df.merge(arp_df, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left")
    n_missing = out["arp_pred"].isna().sum()
    if n_missing > 0:
        out["arp_pred"] = out["arp_pred"].fillna(arp_df["arp_pred"].median())
    return out


def get_random_split(n_rows, train_frac=0.80, seed=SEED):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows)
    n_split = int(n_rows * train_frac)
    return perm[:n_split], perm[n_split:]
""")

code("""# === LightGBM training (used for L7arp and L14arp) ===

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.015,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 30,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": SEED,
}


def train_lgbm(feature_cols, X_full, y_full, X_test, train_idx, val_idx,
               max_rounds=8000, early_stop=200, n_seeds=7, label="lgbm"):
    \"\"\"Train LightGBM with sentinel + multi-seed bag pattern.

    Returns (test_pred_avg, sentinel_val_pred_avg, sentinel_best_iter).
    \"\"\"
    sanitized = [slug(c) for c in feature_cols]

    # Stage 1: find best_iter via 80/20 sentinel
    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        LGBM_PARAMS, dtr,
        num_boost_round=max_rounds,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stop, verbose=False)],
    )
    best_iter = sentinel.best_iteration

    # Stage 2: refit on FULL data with multiple seeds, average test preds
    test_preds, val_preds = [], []
    for seed in range(n_seeds):
        params = {**LGBM_PARAMS, "seed": seed,
                  "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        val_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0))
        test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0))
    print(f"  [{label}] best_iter={best_iter}  bagged {n_seeds} seeds")
    return np.mean(test_preds, axis=0), np.mean(val_preds, axis=0), best_iter


# === CatBoost training (used for L8arp and L16arp) ===

CB_PARAMS = {
    "loss_function": "RMSE",
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "min_data_in_leaf": 20,
    "subsample": 0.85,
    "rsm": 0.85,
    "border_count": 254,
    "verbose": 0,
    "random_seed": SEED,
    "thread_count": -1,
    "bootstrap_type": "Bernoulli",
}


def train_catboost(feature_cols, X_full, y_full, X_test, train_idx, val_idx,
                    max_iter=6000, early_stop=200, n_seeds=5, label="cb"):
    sentinel = CatBoostRegressor(iterations=max_iter, **CB_PARAMS)
    sentinel.fit(X_full[train_idx], y_full[train_idx],
                  eval_set=(X_full[val_idx], y_full[val_idx]),
                  early_stopping_rounds=early_stop, verbose=False)
    best_iter = sentinel.get_best_iteration()

    test_preds, val_preds = [], []
    for seed in range(n_seeds):
        params = {**CB_PARAMS, "random_seed": seed}
        m = CatBoostRegressor(iterations=int(best_iter * 1.05), **params)
        m.fit(X_full, y_full, verbose=False)
        val_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0))
        test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0))
    print(f"  [{label}] best_iter={best_iter}  bagged {n_seeds} seeds")
    return np.mean(test_preds, axis=0), np.mean(val_preds, axis=0), best_iter


# === XGBoost training (used for L10arp and L17arp) ===

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "device": "cpu",
    "seed": SEED,
    "verbosity": 0,
}


def train_xgboost(feature_cols, X_full, y_full, X_test, train_idx, val_idx,
                   max_rounds=8000, early_stop=200, n_seeds=5, label="xgb"):
    sanitized = [slug(c) for c in feature_cols]

    dtr = xgb.DMatrix(X_full[train_idx], label=y_full[train_idx], feature_names=sanitized)
    dva = xgb.DMatrix(X_full[val_idx], label=y_full[val_idx], feature_names=sanitized)
    sentinel = xgb.train(
        XGB_PARAMS, dtr, num_boost_round=max_rounds,
        evals=[(dva, "val")], early_stopping_rounds=early_stop, verbose_eval=False,
    )
    best_iter = sentinel.best_iteration

    dfull = xgb.DMatrix(X_full, label=y_full, feature_names=sanitized)
    dtest = xgb.DMatrix(X_test, feature_names=sanitized)
    dval = xgb.DMatrix(X_full[val_idx], feature_names=sanitized)
    test_preds, val_preds = [], []
    for seed in range(n_seeds):
        params = {**XGB_PARAMS, "seed": seed}
        m = xgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        val_preds.append(np.maximum(np.expm1(np.maximum(m.predict(dval), 0.0)), 0.0))
        test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(dtest), 0.0)), 0.0))
    print(f"  [{label}] best_iter={best_iter}  bagged {n_seeds} seeds")
    return np.mean(test_preds, axis=0), np.mean(val_preds, axis=0), best_iter
""")

# v2 trio training section
md("""### 6a. Train v2 trio with `arp_pred` (L7arp, L8arp, L10arp)

Each model uses the v2 feature matrix at the test cutoff (2015-10-31) plus
the AR(p) prediction column. Training data is 8,360 train customers; test
predictions are for 3,584 test customers.
""")

code("""# Build v2 feature matrix with arp_pred column
real_v2_arp = merge_arp_v2(real_v2, arp_features, cutoff_month=10, cutoff_year=2015)
feature_cols_v2 = [c for c in real_v2_arp.columns if c != "UniqueID"]
assert "arp_pred" in feature_cols_v2

real_train_v2 = real_v2_arp[real_v2_arp["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
real_test_v2 = (real_v2_arp[real_v2_arp["UniqueID"].isin(test_ids)]
                 .set_index("UniqueID").reindex(test_ids).reset_index())

X_full_v2 = real_train_v2[feature_cols_v2].to_numpy(dtype=np.float64)
y_full_v2 = np.log1p(real_train_v2["next_3m_txn_count"].to_numpy(dtype=np.float64))
actual_full_v2 = real_train_v2["next_3m_txn_count"].to_numpy()
X_test_v2 = real_test_v2[feature_cols_v2].to_numpy(dtype=np.float64)

train_idx_v2, val_idx_v2 = get_random_split(len(X_full_v2))
print(f"  v2 features: {len(feature_cols_v2)}  train rows: {len(X_full_v2)}  test rows: {len(X_test_v2)}")
print(f"  sentinel split: train={len(train_idx_v2)}, val={len(val_idx_v2)}")
""")

code("""# Train L7arp (LightGBM v2 + arp_pred) — 7 seeds
banner("L7arp: LightGBM v2 + arp_pred")
L7arp_test, L7arp_val, _ = train_lgbm(
    feature_cols_v2, X_full_v2, y_full_v2, X_test_v2,
    train_idx_v2, val_idx_v2, n_seeds=7, label="L7arp",
)
print(f"  test pred: mean={L7arp_test.mean():.2f}  std={L7arp_test.std():.2f}  max={L7arp_test.max():.0f}")
print(f"  in-bag val rmsle: {rmsle(actual_full_v2[val_idx_v2], L7arp_val):.5f}")
""")

code("""# Train L8arp (CatBoost v2 + arp_pred) — 5 seeds
banner("L8arp: CatBoost v2 + arp_pred")
L8arp_test, L8arp_val, _ = train_catboost(
    feature_cols_v2, X_full_v2, y_full_v2, X_test_v2,
    train_idx_v2, val_idx_v2, n_seeds=5, label="L8arp",
)
print(f"  test pred: mean={L8arp_test.mean():.2f}  std={L8arp_test.std():.2f}  max={L8arp_test.max():.0f}")
print(f"  in-bag val rmsle: {rmsle(actual_full_v2[val_idx_v2], L8arp_val):.5f}")
""")

code("""# Train L10arp (XGBoost v2 + arp_pred) — 5 seeds
banner("L10arp: XGBoost v2 + arp_pred")
L10arp_test, L10arp_val, _ = train_xgboost(
    feature_cols_v2, X_full_v2, y_full_v2, X_test_v2,
    train_idx_v2, val_idx_v2, n_seeds=5, label="L10arp",
)
print(f"  test pred: mean={L10arp_test.mean():.2f}  std={L10arp_test.std():.2f}  max={L10arp_test.max():.0f}")
print(f"  in-bag val rmsle: {rmsle(actual_full_v2[val_idx_v2], L10arp_val):.5f}")

# v2 trio average (one of two ensemble clusters)
v2_trio_arp = (L7arp_test + L8arp_test + L10arp_test) / 3
print(f"\\n  v2_trio_arp average: mean={v2_trio_arp.mean():.2f}  median={np.median(v2_trio_arp):.0f}")
""")

# MW trio training
md("""### 6b. Train MW trio with `arp_pred` (L14arp, L16arp, L17arp)

Same 3 architectures, but training on the multi-window stack (~42k rows
across 4 cutoffs). Sentinel is now LB-like: train on cutoffs 01/04/07,
validate on 2015_10 using the real `Train.csv` labels.
""")

code("""# Build multi-window stack with arp_pred
mw_train_arp = merge_arp_mw(mw_train, arp_features)
mw_test_arp = merge_arp_mw(mw_test, arp_features)

feature_cols_mw = [
    c for c in mw_train_arp.columns
    if c not in ("UniqueID", "next_3m_txn_count", "window_label")
]
assert "arp_pred" in feature_cols_mw

X_full_mw = mw_train_arp[feature_cols_mw].to_numpy(dtype=np.float64)
y_full_mw = np.log1p(mw_train_arp["next_3m_txn_count"].to_numpy(dtype=np.float64))
actual_full_mw = mw_train_arp["next_3m_txn_count"].to_numpy()
X_test_mw = mw_test_arp[feature_cols_mw].to_numpy(dtype=np.float64)

# LB-like sentinel: train on 01/04/07, val on 2015_10 (real labels)
is_val_mw = (mw_train_arp["window_label"] == "2015_10").to_numpy()
train_idx_mw = np.where(~is_val_mw)[0]
val_idx_mw = np.where(is_val_mw)[0]
test_ids_mw = mw_test_arp["UniqueID"].astype(str).tolist()
assert test_ids_mw == test_ids, "MW test ID order doesn't match test_ids"

print(f"  MW features: {len(feature_cols_mw)}  train rows: {len(X_full_mw)}  test rows: {len(X_test_mw)}")
print(f"  sentinel split: train={len(train_idx_mw)} (cutoffs 01/04/07), val={len(val_idx_mw)} (2015_10)")
""")

code("""# Train L14arp (LightGBM multi-window + arp_pred) — 7 seeds, larger best_iter ceiling
banner("L14arp: LightGBM multi-window + arp_pred")
L14arp_test, L14arp_val, _ = train_lgbm(
    feature_cols_mw, X_full_mw, y_full_mw, X_test_mw,
    train_idx_mw, val_idx_mw,
    max_rounds=12000, early_stop=250, n_seeds=7, label="L14arp",
)
print(f"  test pred: mean={L14arp_test.mean():.2f}  std={L14arp_test.std():.2f}  max={L14arp_test.max():.0f}")
print(f"  bagged val rmsle (2015_10): {rmsle(actual_full_mw[val_idx_mw], L14arp_val):.5f}")
""")

code("""# Train L16arp (CatBoost multi-window + arp_pred) — 5 seeds
banner("L16arp: CatBoost multi-window + arp_pred")
L16arp_test, L16arp_val, _ = train_catboost(
    feature_cols_mw, X_full_mw, y_full_mw, X_test_mw,
    train_idx_mw, val_idx_mw,
    max_iter=12000, early_stop=250, n_seeds=5, label="L16arp",
)
print(f"  test pred: mean={L16arp_test.mean():.2f}  std={L16arp_test.std():.2f}  max={L16arp_test.max():.0f}")
print(f"  bagged val rmsle (2015_10): {rmsle(actual_full_mw[val_idx_mw], L16arp_val):.5f}")
""")

code("""# Train L17arp (XGBoost multi-window + arp_pred) — 5 seeds
banner("L17arp: XGBoost multi-window + arp_pred")
L17arp_test, L17arp_val, _ = train_xgboost(
    feature_cols_mw, X_full_mw, y_full_mw, X_test_mw,
    train_idx_mw, val_idx_mw,
    max_rounds=12000, early_stop=250, n_seeds=5, label="L17arp",
)
print(f"  test pred: mean={L17arp_test.mean():.2f}  std={L17arp_test.std():.2f}  max={L17arp_test.max():.0f}")
print(f"  bagged val rmsle (2015_10): {rmsle(actual_full_mw[val_idx_mw], L17arp_val):.5f}")
""")

# MLP without arp
md("""### 6c. Train MLP multi-window (NO `arp_pred`) — L18

The MLP is the only model class that's structurally different from the
GBMs (continuous decision surface vs axis-aligned splits). It sits at
Pearson 0.97-0.98 vs the v2 GBMs — much more decorrelated than the GBMs
are with each other (0.997+).

**Why no `arp_pred`:** we tested the MLP-with-AR(p) version (E112_full7_arp)
on the leaderboard and it lost (0.37860 vs E111's 0.37797). MLPs are
sensitive to redundant inputs in a way trees aren't — adding a feature that
correlates with existing ones (the AR(p) signal overlaps with monthly count
features the MLP already sees) shifts the loss landscape and makes the MLP
fit slightly worse. So **L18 uses the original multi-window features without `arp_pred`**.

Preprocessing: `QuantileTransformer` to standard normal — handles the heavy
tails of count features without information loss. Neural networks need
this; trees don't (they're scale-invariant).
""")

code("""# Train L18 (MLP multi-window, NO arp_pred) — 5 seeds
MLP_PARAMS = {
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,                 # L2 regularization (acts as dropout-equivalent)
    "batch_size": 256,
    "learning_rate_init": 1e-3,
    "max_iter": 200,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 20,
    "tol": 1e-5,
    "verbose": False,
}

banner("L18: MLP multi-window (no arp_pred)")

# IMPORTANT: this uses the original multi-window features, NOT mw_train_arp.
# arp_pred is intentionally excluded (it hurt MLP performance — see narrative above).
feature_cols_mlp = [c for c in mw_train.columns
                     if c not in ("UniqueID", "next_3m_txn_count", "window_label")]
X_full_mlp = mw_train[feature_cols_mlp].to_numpy(dtype=np.float64)
y_full_mlp = np.log1p(mw_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
actual_full_mlp = mw_train["next_3m_txn_count"].to_numpy()
X_test_mlp = mw_test[feature_cols_mlp].to_numpy(dtype=np.float64)

# QuantileTransformer to normal (NN-friendly)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                         subsample=20_000, random_state=SEED)
X_full_mlp_t = qt.fit_transform(X_full_mlp).astype(np.float32)
X_test_mlp_t = qt.transform(X_test_mlp).astype(np.float32)

is_val_mlp = (mw_train["window_label"] == "2015_10").to_numpy()
val_idx_mlp = np.where(is_val_mlp)[0]

L18_test_seeds = []
L18_val_seeds = []
for seed in range(5):
    params = {**MLP_PARAMS, "random_state": seed}
    mlp = MLPRegressor(**params)
    mlp.fit(X_full_mlp_t, y_full_mlp)
    pred_va = np.maximum(np.expm1(np.maximum(mlp.predict(X_full_mlp_t[val_idx_mlp]), 0.0)), 0.0)
    pred_te = np.maximum(np.expm1(np.maximum(mlp.predict(X_test_mlp_t), 0.0)), 0.0)
    L18_val_seeds.append(pred_va)
    L18_test_seeds.append(pred_te)

L18_test = np.mean(L18_test_seeds, axis=0)
L18_val = np.mean(L18_val_seeds, axis=0)
print(f"  test pred: mean={L18_test.mean():.2f}  std={L18_test.std():.2f}  max={L18_test.max():.0f}")
print(f"  bagged val rmsle (2015_10): {rmsle(actual_full_mlp[val_idx_mlp], L18_val):.5f}")

# mw_quad average (the second ensemble cluster)
mw_quad = (L14arp_test + L16arp_test + L17arp_test + L18_test) / 4
print(f"\\n  mw_quad average: mean={mw_quad.mean():.2f}  median={np.median(mw_quad):.0f}")
""")

# =============================================================================
# Section 7: E111 ensemble
# =============================================================================
md("""## 7. E111 ensemble — balanced 0.5/0.5 cluster averaging

$$E_{111} = 0.5 \\cdot \\text{v2\\_trio\\_arp} + 0.5 \\cdot \\text{mw\\_quad}$$

### Why this exact structure (and not some "optimal" weights)

We extensively tested learnable ensemble weights:
- Nelder-Mead optimization on out-of-fold predictions
- Per-model isotonic calibration
- Stacked Ridge meta-learner

**All of them lost on the leaderboard.** The reason is what we called the
**OOF→LB overfit tax**: any weights/calibration tuned on out-of-fold
predictions of the 8,360-customer training set transfer poorly to the
3,584-customer test set. The two populations behave differently enough that
"optimal-on-OOF" weights are structurally biased toward train-set noise.

Numerically, every 0.001 improvement in OOF translated to 0.0005 to
**−0.005** (worse!) on the leaderboard. Optimizing OOF was actively harmful.

The fix: **use ensemble structures with zero free parameters.** A balanced
mean has no parameters to fit, so there's nothing to overfit.
- The two clusters (v2 vs MW) get equal 0.5 weight.
- Within each cluster, all members get equal weight.
- This is the only "tuning" — and it's structural, not learned.

### Why two clusters and not just "average all 7 models"

The two clusters have very different correlation structures:
- The v2 trio is highly internally correlated (Pearson 0.997+)
- The mw_quad has more diversity because the MLP brings 0.97-0.98 corr

Averaging all 7 equally would over-weight the redundant v2 trio. Putting
them in their own cluster and giving the cluster a fixed 0.5 weight
balances the diversity.
""")

code("""# === E111 ensemble ===

E111 = 0.5 * v2_trio_arp + 0.5 * mw_quad

print("E111_full_arp prediction stats:")
print(f"  min:    {E111.min():.2f}")
print(f"  max:    {E111.max():.2f}")
print(f"  mean:   {E111.mean():.2f}")
print(f"  median: {np.median(E111):.2f}")
print(f"  rows:   {len(E111)}  (expected {EXPECTED_TEST_ROWS})")
assert len(E111) == EXPECTED_TEST_ROWS
assert (E111 >= 0).all(), "negative predictions present"
assert not np.isnan(E111).any(), "NaN in predictions"

# Component breakdown
print("\\nComponent breakdown:")
print(f"  v2_trio_arp (mean of L7arp, L8arp, L10arp): mean={v2_trio_arp.mean():.2f}")
print(f"  mw_quad (mean of L14arp, L16arp, L17arp, L18): mean={mw_quad.mean():.2f}")
""")

# =============================================================================
# Section 8: Submission file
# =============================================================================
md("""## 8. Generate the Zindi submission file

Two formats are written:

1. **`E111_full_arp__raw_local.csv`** — raw predictions (for local
   `evaluate.py` if you have ground-truth reference labels)
2. **`E111_full_arp__log1p_zindi.csv`** — `log1p(predictions)` format that
   the Zindi platform expects

The Zindi format applies `log1p` to your predictions BEFORE computing RMSE,
so we pre-transform here. Locally, `evaluate.py` applies `log1p` itself
inside the `rmsle` function, so we hand it raw counts.
""")

code("""# === Make submission files ===

def make_submission(customer_ids, predictions_raw, name, out_dir=SUBS_DIR):
    \"\"\"Write submission in BOTH formats with full assertion battery.\"\"\"
    out_dir.mkdir(parents=True, exist_ok=True)

    customer_ids = pd.Series(customer_ids).astype(str).reset_index(drop=True)
    predictions_raw = np.asarray(predictions_raw, dtype=np.float64)

    # Assertions
    assert len(customer_ids) == len(predictions_raw)
    assert not np.isnan(predictions_raw).any()
    assert (predictions_raw >= 0).all()
    assert not customer_ids.duplicated().any()
    test_ids_set = set(pd.read_csv(RAW_DIR / "Test.csv")["UniqueID"].astype(str))
    sub_ids = set(customer_ids)
    assert sub_ids == test_ids_set, "submission UniqueIDs must match Test.csv exactly"
    assert len(customer_ids) == EXPECTED_TEST_ROWS

    # Raw format (for local evaluate.py)
    raw_df = pd.DataFrame({"UniqueID": customer_ids, "next_3m_txn_count": predictions_raw})
    raw_path = out_dir / f"{name}__raw_local.csv"
    raw_df.to_csv(raw_path, index=False)

    # Log1p format (for Zindi upload)
    log1p_df = pd.DataFrame({"UniqueID": customer_ids,
                              "next_3m_txn_count": np.log1p(predictions_raw)})
    log1p_path = out_dir / f"{name}__log1p_zindi.csv"
    log1p_df.to_csv(log1p_path, index=False)

    print(f"  ✓ wrote {raw_path.name} + {log1p_path.name}")
    print(f"    pred: min={predictions_raw.min():.2f}  max={predictions_raw.max():.2f}  "
          f"mean={predictions_raw.mean():.2f}  median={np.median(predictions_raw):.2f}")
    return {"raw_local": raw_path, "log1p_zindi": log1p_path}


paths = make_submission(test_ids, E111, "E111_full_arp")
print("\\nSubmission ready for upload to Zindi:")
print(f"  {paths['log1p_zindi']}")
""")

# =============================================================================
# Verification cell
# =============================================================================
md("""## 9. Self-verification — confirm reproduction

If the cached `E111_full_arp__log1p_zindi.csv` exists from a previous run,
this cell verifies the new run is byte-identical.
""")

code("""# === Self-verification ===
import hashlib

def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()

new_path = SUBS_DIR / "E111_full_arp__log1p_zindi.csv"
print(f"new file:    {new_path.name}  md5={md5(new_path)}")

# If we have a backup from a previous reproduction, compare
backup_path = ARTIFACTS / "_repro_backup" / "E111_full_arp__log1p_zindi.csv"
if backup_path.exists():
    print(f"backup:      {backup_path.name}  md5={md5(backup_path)}")
    if md5(new_path) == md5(backup_path):
        print("\\n  ✓ BYTE-IDENTICAL match — reproduction confirmed.")
    else:
        # Fall back to numeric comparison
        new_df = pd.read_csv(new_path).sort_values("UniqueID").reset_index(drop=True)
        old_df = pd.read_csv(backup_path).sort_values("UniqueID").reset_index(drop=True)
        diff = (new_df["next_3m_txn_count"] - old_df["next_3m_txn_count"]).abs()
        print(f"\\n  numeric diff: max={diff.max():.10f}  mean={diff.mean():.10f}")
        if diff.max() < 1e-6:
            print("  ✓ Numerically identical (any byte diff is just float formatting)")
        else:
            print("  ⚠ Numeric diff above tolerance — investigate library version mismatch")
else:
    print("\\n  No backup to compare against (this is the first run).")
""")

# =============================================================================
# Appendix
# =============================================================================
md("""## Appendix — what we tried that didn't work

For full transparency, here are the major ideas we tested that *didn't* improve
on the baseline. Each one is a confirmed dead-end on this dataset:

### Calibration / weight optimization (lost ~0.0007 on LB)
- Per-model isotonic calibration on OOF predictions
- Nelder-Mead optimization of ensemble weights on OOF predictions
- Per-model bias correction

All of these "improved" OOF RMSLE but lost on the leaderboard. The
**OOF→LB overfit tax** is the central learning of this project: optimization
of any kind on OOF transfers poorly to test customers. Equal-weight
ensembles win because they have nothing to overfit.

### Weak-but-decorrelated standalone models added at low weight (lost 0.0001-0.0006)
- AR(p) per-customer as standalone ensemble member at 5-10% weight
- ExtraTrees on multi-window stack
- LGBM trained on demographics+financials only (no transactions)
- Quantile LGBM (q=0.5)

These models had Pearson 0.83-0.95 vs the main ensemble (very decorrelated)
but their standalone RMSLE was so high (0.6+) that the bias they injected
exceeded the variance reduction from decorrelation. Same lesson:
decorrelation is necessary but not sufficient — the candidate also needs
to be reasonably accurate standalone.

### Per-month target decomposition (gated out before submission)
Train 3 LGBMs predicting m1, m2, m3 separately and sum. Per-month LGBM was
0.99856 correlated with the standard multi-window LGBM — trees can already
implicitly decompose 3-month predictions, so explicit decomposition is
redundant.

### Hand-crafted feature additions that hurt
- v3 features (54 added: kurtosis, skew, day-of-week, 3-way interactions): every
  model got worse
- Holiday/seasonal indicators: 0.1% feature importance — model already knew
  seasonality from existing per-month count features
- Hyperparameter-diverse LGBMs (deep+fast / shallow+slow / DART): all 0.997+
  correlated; data dominates within the LGBM family

### MLP with `arp_pred` (lost 0.0006 on LB)
Per the narrative in section 6c — included here as a confirmed dead-end.

### Aggregation function changes (lost ~0.001 on LB)
- Per-customer median of base 7 predictions
- Trimmed mean (drop top + bottom)
- Geometric mean (log-space averaging)

Arithmetic mean is the right aggregator for our prediction calibration.
Other aggregators introduce bias.

---

## Summary of why E111 worked

1. **Genuinely diverse base models**: 3 GBM architectures + MLP, with
   multi-window training providing additional decorrelation
2. **AR(p) feature added cheap incremental information** that trees can use
   but can't construct internally from snapshot lags
3. **Balanced 0.5/0.5 cluster-averaging** ensemble with zero free
   parameters — nothing to overfit to OOF
4. **Multi-seed bagging on full data** — variance reduction without losing
   training rows to held-out folds
5. **No OOF-driven optimization** — every component was either
   feature-engineered explicitly or trained with a deterministic recipe

The 12th place is the result of stacking small wins (each ~0.0003-0.0005 LB)
from these structural choices, while avoiding the larger losses (0.001-0.005)
that OOF-driven tuning produced.
""")

# =============================================================================
# Write the notebook
# =============================================================================
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11.13",
    },
}

OUT_PATH = "notebooks/nedbank_e111_pipeline.ipynb"
import os
os.makedirs("notebooks", exist_ok=True)
with open(OUT_PATH, "w") as f:
    nbf.write(nb, f)

print(f"Wrote notebook to {OUT_PATH}")
print(f"Cells: {len(cells)}")
