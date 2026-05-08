"""Phase 22 — Add explicit holiday/seasonal features and retrain LGBM-MW (L26).

REASONING
---------
Test target window: Nov 2015 - Jan 2016 (Christmas + New Year + back-to-school).
75% of training rows have non-holiday target windows. The cutoff_month feature
(4 distinct values: 1, 4, 7, 10) is too coarse for the model to fit the
seasonal surge precisely.

Adding explicit features that encode "target window contains holiday months":
  target_includes_dec      : 1 if target window includes December
  target_includes_jan      : 1 if target window includes January
  target_includes_holiday  : 1 if any of [Nov, Dec, Jan]
  target_n_holiday_months  : 0..3 count
  cutoff_holiday_distance  : months from cutoff_end to next December
  customer_dec_avg_2014    : per-customer Dec 2014 txn count (last year's Dec)
  customer_jan_avg_2014_15 : per-customer avg of Jan 2014 + Jan 2015
  customer_holiday_lift_2014: ratio of (Nov-Jan 2014-15) / (avg of all other 3-month windows)

The last three are CUSTOMER-LEVEL holiday signals — captures whether THIS
customer is a "holiday spender" or not. Most powerful signal.

For Aug-Oct/May-Jul/Feb-Apr target windows: holiday flags = 0 (most rows).
For Nov-Jan target window: flags = 1 (test set + 0% of train).

This is a true generalization signal — the model can learn "if target_includes_dec=1
AND customer_dec_avg_2014 high, predict higher".

OUTPUTS
-------
    artifacts/features/multiwindow_train_v2_holiday.parquet
    artifacts/features/multiwindow_test_v2_holiday.parquet
    artifacts/submissions/L26_lgbm_holiday__*.csv
    artifacts/models/lgbm_holiday.json
"""

from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_SEEDS_FINAL = 7

# Define each cutoff's target window months (0=Jan..11=Dec)
TARGET_WINDOWS = {
    "2015_01": (2, 3, 4),    # Feb-Apr → no holiday
    "2015_04": (5, 6, 7),    # May-Jul → no holiday
    "2015_07": (8, 9, 10),   # Aug-Oct → no holiday
    "2015_10": (11, 12, 1),  # Nov-Jan → 3 holiday months (using 12 for Dec, 1 for Jan)
}

HOLIDAY_MONTHS = {11, 12, 1}  # November, December, January

LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.015, "num_leaves": 31, "max_depth": -1,
    "min_child_samples": 30, "feature_fraction": 0.9,
    "bagging_fraction": 0.9, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 0.1, "verbose": -1, "seed": SEED,
}


def slug(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


def add_holiday_features(df, txn, cutoff_label):
    """Add holiday features to a dataframe given the cutoff label.
    df should have a UniqueID column. txn is the full txn dataframe.
    """
    df = df.copy()
    target_months = TARGET_WINDOWS[cutoff_label]

    # Target-window flags (constant for all rows of this cutoff)
    df["target_includes_nov"] = float(11 in target_months)
    df["target_includes_dec"] = float(12 in target_months)
    df["target_includes_jan"] = float(1 in target_months)
    df["target_n_holiday_months"] = float(sum(1 for m in target_months if m in HOLIDAY_MONTHS))
    df["target_includes_holiday"] = float(df["target_n_holiday_months"].iloc[0] > 0)

    # Months from cutoff_end (= start of target window - 1 day) to next December
    cutoff_month = {"2015_01": 1, "2015_04": 4, "2015_07": 7, "2015_10": 10}[cutoff_label]
    df["cutoff_holiday_distance"] = float((12 - cutoff_month) % 12)

    # ---- Customer-level holiday history features ----
    # For each customer, compute their txn count in:
    #   Dec 2014 (most recent December, for all 4 cutoffs this is in the past)
    #   Nov 2014 + Dec 2014 + Jan 2015 = "holiday season 2014/15"
    #   Comparison against same customer's all-time per-quarter average
    txn = txn.copy()
    txn["year"] = txn["TransactionDate"].dt.year
    txn["month"] = txn["TransactionDate"].dt.month

    # Dec 2014 count
    dec_2014 = txn[(txn["year"] == 2014) & (txn["month"] == 12)].groupby("UniqueID").size()
    # Nov 2014 count
    nov_2014 = txn[(txn["year"] == 2014) & (txn["month"] == 11)].groupby("UniqueID").size()
    # Jan 2015 count (only available for cutoffs after Jan 2015 — Cutoff_2015_01 has features ≤ Jan 31 2015 so Jan 2015 IS in features for that cutoff... but we built features at end-of-Jan 2015, so Jan 2015 is the most recent month feature.)
    jan_2015 = txn[(txn["year"] == 2015) & (txn["month"] == 1)].groupby("UniqueID").size()

    df = df.merge(
        dec_2014.rename("customer_dec_2014_count").reset_index(),
        on="UniqueID", how="left",
    )
    df = df.merge(
        nov_2014.rename("customer_nov_2014_count").reset_index(),
        on="UniqueID", how="left",
    )
    df = df.merge(
        jan_2015.rename("customer_jan_2015_count").reset_index(),
        on="UniqueID", how="left",
    )
    df["customer_dec_2014_count"] = df["customer_dec_2014_count"].fillna(0).astype(float)
    df["customer_nov_2014_count"] = df["customer_nov_2014_count"].fillna(0).astype(float)
    df["customer_jan_2015_count"] = df["customer_jan_2015_count"].fillna(0).astype(float)

    # Total Nov 2014 - Jan 2015 (last year's holiday season)
    df["customer_holiday_2014_15_count"] = (
        df["customer_dec_2014_count"]
        + df["customer_nov_2014_count"]
        + df["customer_jan_2015_count"]
    )

    # Customer-level "holiday lift": (Holiday 2014/15) vs (3-month average over all months)
    # Use existing txn_count_all from features as denominator approximation
    # Months elapsed roughly = (cutoff_date - first_txn) / 30. We'll use txn_count_all / 36 (3 years) as a proxy.
    # Simpler: just use raw count, model can learn the shape.

    return df


def main():
    banner("Phase 22 — Holiday features + retrain LGBM-MW (L26)")
    t_start = time.time()

    data = load_all()
    txn = data["txn"]

    # Load existing MW data
    mw_train = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    mw_test = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    print(f"  MW train rows: {len(mw_train)}", flush=True)
    print(f"  MW test rows : {len(mw_test)}", flush=True)

    # ---- Add holiday features per cutoff ----
    banner("Adding holiday features")
    train_per_window = []
    for label, _ in TARGET_WINDOWS.items():
        sub = mw_train[mw_train["window_label"] == label].copy()
        if len(sub) == 0:
            continue
        sub = add_holiday_features(sub, txn, label)
        print(f"  {label}: {len(sub)} rows + {sub.shape[1] - mw_train.shape[1]} new cols", flush=True)
        train_per_window.append(sub)
    mw_train_h = pd.concat(train_per_window, ignore_index=True)

    # Test: cutoff is always 2015_10
    mw_test_h = add_holiday_features(mw_test, txn, "2015_10")
    print(f"  test: {len(mw_test_h)} rows + {mw_test_h.shape[1] - mw_test.shape[1]} new cols", flush=True)

    # Save updated parquets for reference
    mw_train_h.to_parquet(OUT_FEATURES / "multiwindow_train_v2_holiday.parquet")
    mw_test_h.to_parquet(OUT_FEATURES / "multiwindow_test_v2_holiday.parquet")

    feature_cols = [
        c for c in mw_train_h.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    sanitized = [slug(c) for c in feature_cols]
    print(f"\n  total features now: {len(feature_cols)}  (was 465 in original L14)", flush=True)

    # ---- Train LGBM-MW with holiday features (mirror L14's structure) ----
    banner("Stage 1 — Sentinel: train on early 3 cutoffs, val on 2015_10 (LB-like)")

    is_val = (mw_train_h["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    X_full = mw_train_h[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(mw_train_h["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = mw_train_h["next_3m_txn_count"].to_numpy()
    test_ids = mw_test_h["UniqueID"].astype(str).tolist()
    X_test = mw_test_h[feature_cols].to_numpy(dtype=np.float64)

    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        LGBM_PARAMS, dtr,
        num_boost_round=12000,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(250, verbose=False),
                   lgb.log_evaluation(500)],
    )
    best_iter = sentinel.best_iteration
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)), 0.0)
    sent_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"\n  sentinel best_iter={best_iter}, val_rmsle={sent_rmsle:.5f}", flush=True)
    print(f"  L14 ref sentinel was 0.38460 — change {sent_rmsle - 0.38460:+.5f}", flush=True)

    # ---- Inspect: did holiday features matter? Top 20 importances ----
    importances = sentinel.feature_importance(importance_type="gain")
    feat_imp = sorted(zip(sanitized, importances), key=lambda x: -x[1])
    holiday_imp_total = sum(i for n, i in feat_imp if n.startswith("target_") or n.startswith("customer_") and ("holiday" in n or "2014" in n or "2015" in n))
    total_imp = sum(importances)
    print(f"\n  holiday features got {100 * holiday_imp_total / total_imp:.1f}% of total importance", flush=True)
    print(f"  top 10 features:", flush=True)
    for name, imp in feat_imp[:10]:
        print(f"    {name:40s}: {imp:.0f} ({100*imp/total_imp:.2f}%)", flush=True)

    # ---- Stage 2: multi-seed bag on full stack ----
    banner(f"Stage 2 — multi-seed bag ({N_SEEDS_FINAL} seeds)")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_FINAL):
        params = {**LGBM_PARAMS, "seed": seed,
                  "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds.append(pred_va)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed} in-bag val rmsle={rmsle(actual_full[val_idx], pred_va):.5f}", flush=True)

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  bagged in-bag val: {val_rmsle_bag:.5f}", flush=True)
    print(f"  test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}", flush=True)

    paths = make_submission(test_ids, test_pred_avg, "L26_lgbm_holiday")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "lgbm_holiday_test_preds.csv", index=False
    )

    summary = {
        "n_features": len(feature_cols),
        "n_holiday_features_added": len([c for c in feature_cols if c.startswith("target_") or "holiday" in c or "2014" in c or "2015" in c]),
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle": float(sent_rmsle),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "holiday_pct_of_importance": float(100 * holiday_imp_total / total_imp),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        "runtime_min": (time.time() - t_start) / 60,
    }
    with open(OUT_MODELS / "lgbm_holiday.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 22 summary")
    print(f"  L14 sentinel was: 0.38460", flush=True)
    print(f"  L26 sentinel    : {sent_rmsle:.5f}  (Δ {sent_rmsle - 0.38460:+.5f})", flush=True)
    print(f"  Holiday features got {100 * holiday_imp_total / total_imp:.1f}% of importance", flush=True)
    print(f"  L26 submission: {paths['log1p_zindi'].relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
