"""Phase 1 EDA — Nedbank Transaction Volume Forecasting Challenge.

Single pass that does all of:
  EDA-01: load + shape inspect
  EDA-02: target distribution
  EDA-03: missingness audit
  EDA-04: leakage scan
  EDA-05: join coverage
  EDA-06: holiday seasonality test
  EDA-07: lag signal check

Outputs:
  - stdout: human-readable summary of every finding
  - artifacts/eda/*.png: plots
  - artifacts/eda/eda_summary.json: machine-readable findings for next phases
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT
EDA_OUT = ROOT / "artifacts" / "eda"
EDA_OUT.mkdir(parents=True, exist_ok=True)

PRED_WINDOW_START = pd.Timestamp("2015-11-01")  # any feature row >= this is leakage
HISTORY_END = pd.Timestamp("2015-10-31")  # nominal end of feature window
SEED = 42

findings: dict = {}


def banner(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ----- EDA-01: load + shape inspect ----------------------------------------
banner("EDA-01: load + shape inspect")

train = pd.read_csv(DATA / "Train.csv")
test = pd.read_csv(DATA / "Test.csv")
demo = pd.read_parquet(DATA / "demographics_clean.parquet")
fin = pd.read_parquet(DATA / "financials_features.parquet")
txn = pd.read_parquet(DATA / "transactions_features.parquet")

for name, df in [("Train", train), ("Test", test), ("demo", demo), ("fin", fin), ("txn", txn)]:
    mem_mb = df.memory_usage(deep=True).sum() / 1024**2
    print(f"  {name:6s}  shape={df.shape}  mem={mem_mb:8.1f} MB")

print("\nTrain dtypes:")
print(train.dtypes.to_string())
print("\nTest dtypes:")
print(test.dtypes.to_string())
print("\ndemo dtypes:")
print(demo.dtypes.to_string())
print("\nfin dtypes:")
print(fin.dtypes.to_string())
print("\ntxn dtypes:")
print(txn.dtypes.to_string())

print("\nTrain head:")
print(train.head().to_string())
print("\ndemo head:")
print(demo.head(3).to_string())
print("\nfin head:")
print(fin.head(3).to_string())
print("\ntxn head:")
print(txn.head(3).to_string())

findings["shapes"] = {
    "train": list(train.shape),
    "test": list(test.shape),
    "demographics": list(demo.shape),
    "financials": list(fin.shape),
    "transactions": list(txn.shape),
}

# ----- EDA-02: target distribution -----------------------------------------
banner("EDA-02: target distribution (Train.next_3m_txn_count)")

y = train["next_3m_txn_count"]
print(f"  count       : {len(y)}")
print(f"  mean        : {y.mean():.2f}")
print(f"  median      : {y.median():.2f}")
print(f"  std         : {y.std():.2f}")
print(f"  min / max   : {y.min()} / {y.max()}")
print(f"  zeros       : {(y == 0).sum()} ({(y == 0).mean() * 100:.2f}%)")
percentiles = [1, 5, 25, 50, 75, 90, 95, 99]
for p in percentiles:
    print(f"  P{p:02d}         : {np.percentile(y, p):.1f}")

print(f"\n  skewness raw     : {stats.skew(y):.3f}")
print(f"  skewness log1p   : {stats.skew(np.log1p(y)):.3f}")
print(f"  kurtosis raw     : {stats.kurtosis(y):.3f}")
print(f"  kurtosis log1p   : {stats.kurtosis(np.log1p(y)):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(y, bins=80, color="steelblue")
axes[0].set_title(f"raw target  (skew={stats.skew(y):.2f})")
axes[0].set_xlabel("next_3m_txn_count")
axes[1].hist(np.log1p(y), bins=80, color="seagreen")
axes[1].set_title(f"log1p target  (skew={stats.skew(np.log1p(y)):.2f})")
axes[1].set_xlabel("log1p(next_3m_txn_count)")
fig.tight_layout()
fig.savefig(EDA_OUT / "target_distribution.png", dpi=110)
plt.close(fig)
print(f"\n  → saved {EDA_OUT / 'target_distribution.png'}")

findings["target"] = {
    "mean": float(y.mean()),
    "median": float(y.median()),
    "std": float(y.std()),
    "min": int(y.min()),
    "max": int(y.max()),
    "zeros_pct": float((y == 0).mean()),
    "skewness_raw": float(stats.skew(y)),
    "skewness_log1p": float(stats.skew(np.log1p(y))),
    "log_transform_decision": "yes" if abs(stats.skew(np.log1p(y))) < abs(stats.skew(y)) else "no",
}

# ----- EDA-03: missingness audit -------------------------------------------
banner("EDA-03: missingness audit")

for name, df in [("Train", train), ("Test", test), ("demo", demo), ("fin", fin), ("txn", txn)]:
    print(f"\n  [{name}]  rows={len(df)}")
    null_pct = df.isna().mean().sort_values(ascending=False) * 100
    for col, pct in null_pct.items():
        if pct > 0:
            print(f"    {col:35s}  {pct:6.2f}%")
    if (null_pct == 0).all():
        print("    (no nulls)")

findings["missingness"] = {
    name: df.isna().mean().to_dict()
    for name, df in [("train", train), ("test", test), ("demographics", demo), ("financials", fin), ("transactions", txn)]
}

# ----- EDA-04: leakage scan ------------------------------------------------
banner("EDA-04: leakage scan (no feature row >= 2015-11-01)")

txn["TransactionDate"] = pd.to_datetime(txn["TransactionDate"])
fin["RunDate"] = pd.to_datetime(fin["RunDate"])

txn_max = txn["TransactionDate"].max()
txn_min = txn["TransactionDate"].min()
fin_max = fin["RunDate"].max()
fin_min = fin["RunDate"].min()

txn_leak = (txn["TransactionDate"] >= PRED_WINDOW_START).sum()
fin_leak = (fin["RunDate"] >= PRED_WINDOW_START).sum()

print(f"  txn date range : {txn_min} → {txn_max}")
print(f"  fin date range : {fin_min} → {fin_max}")
print(f"  txn rows >= 2015-11-01 : {txn_leak}")
print(f"  fin rows >= 2015-11-01 : {fin_leak}")

if txn_leak == 0 and fin_leak == 0:
    print("  ✓ NO LEAKAGE — all feature dates strictly before the prediction window")
else:
    print("  ✗ LEAKAGE DETECTED — feature data inside prediction window!")

findings["leakage"] = {
    "txn_max_date": str(txn_max),
    "txn_min_date": str(txn_min),
    "fin_max_date": str(fin_max),
    "fin_min_date": str(fin_min),
    "txn_rows_in_target_window": int(txn_leak),
    "fin_rows_in_target_window": int(fin_leak),
    "passed": bool(txn_leak == 0 and fin_leak == 0),
}

# ----- EDA-05: join coverage -----------------------------------------------
banner("EDA-05: join coverage (Train/Test × feature tables)")

train_ids = set(train["UniqueID"])
test_ids = set(test["UniqueID"])
all_ids = train_ids | test_ids

txn_ids = set(txn["UniqueID"].unique())
fin_ids = set(fin["UniqueID"].unique())
demo_ids = set(demo["UniqueID"].unique())

print(f"  train customers : {len(train_ids)}")
print(f"  test  customers : {len(test_ids)}")
print(f"  union           : {len(all_ids)}")
print(f"  demo customers  : {len(demo_ids)}  (covers union: {len(all_ids & demo_ids)})")
print(f"  txn  customers  : {len(txn_ids)}   (covers union: {len(all_ids & txn_ids)})")
print(f"  fin  customers  : {len(fin_ids)}   (covers union: {len(all_ids & fin_ids)})")

train_no_txn = len(train_ids - txn_ids)
test_no_txn = len(test_ids - txn_ids)
train_no_fin = len(train_ids - fin_ids)
test_no_fin = len(test_ids - fin_ids)
train_no_demo = len(train_ids - demo_ids)
test_no_demo = len(test_ids - demo_ids)

print(f"\n  train customers WITHOUT txn  : {train_no_txn}")
print(f"  test  customers WITHOUT txn  : {test_no_txn}")
print(f"  train customers WITHOUT fin  : {train_no_fin}")
print(f"  test  customers WITHOUT fin  : {test_no_fin}")
print(f"  train customers WITHOUT demo : {train_no_demo}")
print(f"  test  customers WITHOUT demo : {test_no_demo}")

findings["join_coverage"] = {
    "train_size": len(train_ids),
    "test_size": len(test_ids),
    "demographics_coverage_union": len(all_ids & demo_ids),
    "transactions_coverage_union": len(all_ids & txn_ids),
    "financials_coverage_union": len(all_ids & fin_ids),
    "train_without_txn": int(train_no_txn),
    "test_without_txn": int(test_no_txn),
    "train_without_fin": int(train_no_fin),
    "test_without_fin": int(test_no_fin),
    "train_without_demo": int(train_no_demo),
    "test_without_demo": int(test_no_demo),
}

# ----- EDA-06 + EDA-07: seasonality + lag signal ---------------------------
banner("EDA-06 + EDA-07: seasonality + lag signal vs target")

# For every train customer, compute txn count in various 3-month windows.
# Then correlate each window's count with target.
windows = {
    "lag_3m_aug_oct_2015": (pd.Timestamp("2015-08-01"), pd.Timestamp("2015-10-31")),
    "lag_6m_may_jul_2015": (pd.Timestamp("2015-05-01"), pd.Timestamp("2015-07-31")),
    "lag_9m_feb_apr_2015": (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-04-30")),
    "lag_12m_nov14_jan15": (pd.Timestamp("2014-11-01"), pd.Timestamp("2015-01-31")),
    "lag_15m_aug_oct_2014": (pd.Timestamp("2014-08-01"), pd.Timestamp("2014-10-31")),
    "lag_24m_nov13_jan14": (pd.Timestamp("2013-11-01"), pd.Timestamp("2014-01-31")),
}

# build counts per customer per window
print("  computing per-customer windowed counts (this takes a moment)...")
txn_train = txn[txn["UniqueID"].isin(train_ids)][["UniqueID", "TransactionDate"]].copy()

window_counts = pd.DataFrame({"UniqueID": list(train_ids)})
for name, (start, end) in windows.items():
    mask = (txn_train["TransactionDate"] >= start) & (txn_train["TransactionDate"] <= end)
    cnt = (
        txn_train.loc[mask]
        .groupby("UniqueID")
        .size()
        .rename(name)
        .reset_index()
    )
    window_counts = window_counts.merge(cnt, on="UniqueID", how="left").fillna({name: 0})

window_counts = window_counts.merge(
    train[["UniqueID", "next_3m_txn_count"]], on="UniqueID", how="left"
)

print("\n  Pearson correlation of (each lag window count) with target:")
print(f"  {'window':25s}  {'pearson':>10s}  {'spearman':>10s}  {'log-pearson':>12s}  {'mean':>8s}")
print("  " + "-" * 72)
target_full = window_counts["next_3m_txn_count"]
target_log = np.log1p(target_full)
correlations = {}
for name in windows:
    feat = window_counts[name]
    feat_log = np.log1p(feat)
    pearson = feat.corr(target_full)
    spearman = feat.corr(target_full, method="spearman")
    log_pearson = feat_log.corr(target_log)
    mean_cnt = feat.mean()
    correlations[name] = {
        "pearson": float(pearson),
        "spearman": float(spearman),
        "log_pearson": float(log_pearson),
        "mean_count": float(mean_cnt),
    }
    print(f"  {name:25s}  {pearson:>10.4f}  {spearman:>10.4f}  {log_pearson:>12.4f}  {mean_cnt:>8.2f}")

findings["window_correlations"] = correlations

# Plot top windows
fig, ax = plt.subplots(figsize=(8, 5))
names = list(correlations.keys())
ax.bar(
    range(len(names)),
    [correlations[n]["log_pearson"] for n in names],
    color="steelblue",
)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha="right")
ax.set_ylabel("Pearson correlation (log1p)")
ax.set_title("Log-target correlation across lag-window txn counts")
ax.axhline(0, color="black", linewidth=0.8)
fig.tight_layout()
fig.savefig(EDA_OUT / "lag_window_correlations.png", dpi=110)
plt.close(fig)
print(f"\n  → saved {EDA_OUT / 'lag_window_correlations.png'}")

# Holiday hypothesis: is lag_12m (same season last year) better than lag_3m (recent persistence)?
lag3 = correlations["lag_3m_aug_oct_2015"]["log_pearson"]
lag12 = correlations["lag_12m_nov14_jan15"]["log_pearson"]
print("\n  Holiday seasonality test:")
print(f"    lag_3m  (Aug-Oct 2015) log-pearson  = {lag3:.4f}")
print(f"    lag_12m (Nov 2014-Jan 2015) log-pearson = {lag12:.4f}")
if lag12 > lag3:
    print("    → seasonality DOMINATES persistence: holiday-window history is the strongest signal")
elif lag12 > 0.6 * lag3:
    print("    → seasonality is competitive with persistence: BOTH features matter")
else:
    print("    → persistence dominates: recent activity matters more than same-season-last-year")

findings["seasonality_dominates_persistence"] = bool(lag12 > lag3)

# ----- save findings -------------------------------------------------------
with open(EDA_OUT / "eda_summary.json", "w") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"\n  → saved {EDA_OUT / 'eda_summary.json'}")

print("\n" + "=" * 70)
print("PHASE 1 EDA COMPLETE")
print("=" * 70)
