"""Phase 23 — Feature-subset LGBM (L27/L28).

REASONING
---------
All 7 base models were trained on the SAME ~465-feature MW data. Their
predictions are highly correlated because they fit the SAME signal pathways
(transaction patterns dominating the importance).

Forcing models to use a DIFFERENT subset of features makes them learn
genuinely different prediction surfaces. Two variants:
  L27 — DEMO+FIN+CUTOFF features only (NO transactions). Predicts purely from
        who the customer is + their financial product mix. Should be much
        weaker standalone but probably <0.93 correlated with the txn-based models.
  L28 — TXN-ONLY (no demographics). Predicts purely from transaction patterns.
        Likely highly correlated with existing models.

L27 is the high-EV bet — it's the orthogonal version we haven't tested.

OUTPUTS
-------
    artifacts/submissions/L27_lgbm_demo_fin__*.csv
    artifacts/submissions/L28_lgbm_txn_only__*.csv
    artifacts/models/feature_subset.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_SEEDS_FINAL = 5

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


def categorize_feature(c: str) -> str:
    """Bucket each feature into its source group."""
    txn_prefixes = (
        "txn_", "type_", "bal_", "debit_ratio_", "active_days_",
        "recency_vs_typical_", "dominant_type", "second_type",
        "last_week", "last_4w", "batch_", "reversal_",
    )
    txn_starts = ("days_since_", "customer_tenure")
    int_prefix = "int_"
    fin_prefixes = ("has_", "fin_")
    demo_prefixes = (
        "Gender_", "IncomeCategory_", "CustomerStatus_", "ClientType_",
        "MaritalStatus_", "OccupationCategory_", "IndustryCategory_",
        "CustomerBankingType_", "CustomerOnboardingChannel_",
        "CountryCodeNationality_", "LowIncomeFlag_",
        "CertificationTypeDescription_", "ContactPreference_",
        "city_bucketed_",
    )
    demo_singles = ("age_capped", "birthdate_implausible", "income_log",
                    "income_raw", "income_missing")
    cutoff_singles = ("cutoff_month", "cutoff_year")

    if c.startswith(txn_prefixes) or c.startswith(txn_starts):
        return "txn"
    if c.startswith(int_prefix):
        return "int_txn"  # interactions involving txn → mostly txn
    if c.startswith(fin_prefixes):
        return "fin"
    if c.startswith(demo_prefixes) or c in demo_singles:
        return "demo"
    if c in cutoff_singles:
        return "cutoff"
    return "other"


def train_subset(name, X_train, y_train, actual_train, X_test, val_idx, sanitized):
    banner(f"Training {name} ({X_train.shape[1]} features)")

    # Sentinel: train on rows where val_idx flag is False, eval on True
    train_mask = ~val_idx
    X_tr = X_train[train_mask]
    y_tr = y_train[train_mask]
    X_va = X_train[val_idx]
    y_va_actual = actual_train[val_idx]

    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
    dva = lgb.Dataset(X_va, label=y_train[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        LGBM_PARAMS, dtr, num_boost_round=12000,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(250, verbose=False),
                   lgb.log_evaluation(500)],
    )
    best_iter = sentinel.best_iteration
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_va, num_iteration=best_iter), 0.0)), 0.0)
    sent_rmsle = rmsle(y_va_actual, pred_va)
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sent_rmsle:.5f}", flush=True)

    # Multi-seed bag
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_FINAL):
        params = {**LGBM_PARAMS, "seed": seed,
                  "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_train, label=y_train, feature_name=sanitized)
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_va), 0.0)), 0.0)
        val_preds.append(pred_va)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed} val={rmsle(y_va_actual, pred_va):.5f}", flush=True)

    test_pred = np.mean(test_preds, axis=0)
    val_pred = np.mean(val_preds, axis=0)
    val_bag = rmsle(y_va_actual, val_pred)
    print(f"  bagged val: {val_bag:.5f}", flush=True)
    return test_pred, sent_rmsle, val_bag, best_iter


def main():
    banner("Phase 23 — Feature-subset LGBMs (L27 demo+fin, L28 txn-only)")
    t_start = time.time()

    mw_train = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    mw_test = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    all_features = [
        c for c in mw_train.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    cats = {c: categorize_feature(c) for c in all_features}

    # Print feature group counts
    from collections import Counter
    counts = Counter(cats.values())
    print(f"  feature groups: {dict(counts)}", flush=True)

    # Define subsets
    demo_fin_features = [c for c in all_features if cats[c] in ("demo", "fin", "cutoff")]
    txn_features = [c for c in all_features if cats[c] in ("txn", "int_txn", "cutoff")]

    print(f"  demo+fin+cutoff: {len(demo_fin_features)} features", flush=True)
    print(f"  txn+cutoff     : {len(txn_features)} features", flush=True)

    is_val = (mw_train["window_label"] == "2015_10").to_numpy()
    test_ids = mw_test["UniqueID"].astype(str).tolist()
    y_full = np.log1p(mw_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = mw_train["next_3m_txn_count"].to_numpy()

    summary = {}

    # ---- L27: DEMO + FIN + CUTOFF only (no txn) ----
    X_train_27 = mw_train[demo_fin_features].to_numpy(dtype=np.float64)
    X_test_27 = mw_test[demo_fin_features].to_numpy(dtype=np.float64)
    sanitized_27 = [slug(c) for c in demo_fin_features]
    test_pred_27, sent_27, bag_27, bi_27 = train_subset(
        "L27_demo_fin", X_train_27, y_full, actual_full, X_test_27, is_val, sanitized_27,
    )
    paths_27 = make_submission(test_ids, test_pred_27, "L27_lgbm_demo_fin")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_27}).to_csv(
        OUT_MODELS / "lgbm_demo_fin_test_preds.csv", index=False
    )
    summary["L27_demo_fin"] = {
        "n_features": len(demo_fin_features),
        "sentinel_val_rmsle": float(sent_27),
        "bagged_val_rmsle": float(bag_27),
        "best_iter": int(bi_27),
    }

    # ---- L28: TXN + CUTOFF only (no demo/fin) ----
    X_train_28 = mw_train[txn_features].to_numpy(dtype=np.float64)
    X_test_28 = mw_test[txn_features].to_numpy(dtype=np.float64)
    sanitized_28 = [slug(c) for c in txn_features]
    test_pred_28, sent_28, bag_28, bi_28 = train_subset(
        "L28_txn_only", X_train_28, y_full, actual_full, X_test_28, is_val, sanitized_28,
    )
    paths_28 = make_submission(test_ids, test_pred_28, "L28_lgbm_txn_only")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_28}).to_csv(
        OUT_MODELS / "lgbm_txn_only_test_preds.csv", index=False
    )
    summary["L28_txn_only"] = {
        "n_features": len(txn_features),
        "sentinel_val_rmsle": float(sent_28),
        "bagged_val_rmsle": float(bag_28),
        "best_iter": int(bi_28),
    }

    summary["runtime_min"] = (time.time() - t_start) / 60
    with open(OUT_MODELS / "feature_subset.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 23 summary")
    print(f"  L27 (demo+fin)  sentinel={sent_27:.5f}  bagged_val={bag_27:.5f}", flush=True)
    print(f"  L28 (txn-only)  sentinel={sent_28:.5f}  bagged_val={bag_28:.5f}", flush=True)
    print(f"  L14 ref         sentinel=0.38460", flush=True)
    print(f"\n  Next: check correlation w/ existing models. Looking for L27 < 0.93 corr.", flush=True)


if __name__ == "__main__":
    main()
