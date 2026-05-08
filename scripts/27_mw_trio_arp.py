"""Phase 27 — Retrain MW trio (LGBM/CatBoost/XGBoost) with arp_pred.

Loads multiwindow_train_v2.parquet + multiwindow_test_v2.parquet and merges
arp_pred from arp_features.parquet keyed by (UniqueID, cutoff_year, cutoff_month).

Each row in multiwindow_train_v2 has its own cutoff (Jan/Apr/Jul/Oct 2015), so
each gets the AR(p) forecast computed AT THAT cutoff. Test rows all use Oct 2015.

Mirrors 08/09/10 exactly except:
  - One extra feature (arp_pred at end of column order)
  - Output filenames suffixed `_arp` (L14arp, L16arp, L17arp)
  - Sentinel still trains on 01/04/07 cutoffs, vals on 2015_10 (LB-like signal)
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
import xgboost as xgb
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_SUBS = ROOT / "artifacts" / "submissions"

SEED = 42
MAX_ROUNDS_LGBM = 12000
EARLY_STOPPING_LGBM = 250
N_SEEDS_LGBM = 7
MAX_ITER_CB = 12000
EARLY_STOPPING_CB = 250
N_SEEDS_CB = 5
MAX_ROUNDS_XGB = 12000
EARLY_STOPPING_XGB = 250
N_SEEDS_XGB = 5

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


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def cached_pred(name: str) -> np.ndarray:
    df = pd.read_csv(OUT_SUBS / f"{name}__raw_local.csv")
    return df["next_3m_txn_count"].to_numpy()


def load_data():
    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")
    train_stack["UniqueID"] = train_stack["UniqueID"].astype(str)
    test_feats["UniqueID"] = test_feats["UniqueID"].astype(str)

    arp = pd.read_parquet(OUT_FEATURES / "arp_features.parquet")
    arp["UniqueID"] = arp["UniqueID"].astype(str)

    # Merge keys: (UniqueID, cutoff_year, cutoff_month). Cast to int to match.
    for df in (train_stack, test_feats):
        df["cutoff_year"] = df["cutoff_year"].astype(np.int64)
        df["cutoff_month"] = df["cutoff_month"].astype(np.int64)

    train_arp = train_stack.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )
    test_arp = test_feats.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )

    n_missing_tr = train_arp["arp_pred"].isna().sum()
    n_missing_te = test_arp["arp_pred"].isna().sum()
    if n_missing_tr > 0 or n_missing_te > 0:
        print(f"  WARN: missing arp_pred train={n_missing_tr}  test={n_missing_te}")
        med = float(arp["arp_pred"].median())
        train_arp["arp_pred"] = train_arp["arp_pred"].fillna(med)
        test_arp["arp_pred"] = test_arp["arp_pred"].fillna(med)

    feature_cols = [
        c for c in train_arp.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    assert "arp_pred" in feature_cols
    print(f"  features: {len(feature_cols)} (was 465, +arp_pred)")
    print(f"  train rows: {len(train_arp)}, test rows: {len(test_arp)}")

    test_ids = test_arp["UniqueID"].tolist()
    X_full = train_arp[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_arp["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_arp["next_3m_txn_count"].to_numpy()
    X_test = test_arp[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_arp["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    print(f"  sentinel split: train={len(train_idx)}  val={len(val_idx)} (2015_10)")

    return (
        feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx,
    )


def run_lgbm(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx):
    banner("Phase 27a — LGBM-MW + arp_pred (L14arp)")
    sanitized = [slug(c) for c in feature_cols]

    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        LGBM_PARAMS, dtr,
        num_boost_round=MAX_ROUNDS_LGBM,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_LGBM, verbose=False)],
    )
    best_iter = sentinel.best_iteration
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)), 0.0)
    sentinel_val = rmsle(actual_full[val_idx], pred_va)
    fi = sentinel.feature_importance(importance_type="gain")
    arp_imp = float(fi[sanitized.index("arp_pred")])
    arp_pct = arp_imp / fi.sum() * 100
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: gain={arp_imp:.1f} ({arp_pct:.2f}% of total)")

    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_LGBM):
        params = {
            **LGBM_PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        val_preds.append(pred_va)
        test_preds.append(pred_te)
    test_avg = np.mean(test_preds, axis=0)
    val_avg = np.mean(val_preds, axis=0)
    val_bag = rmsle(actual_full[val_idx], val_avg)
    print(f"  bagged val rmsle (2015_10): {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L14arp_lgbm_mw")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "lgbm_mw_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_pct": float(arp_pct),
    }


def run_catboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx):
    banner("Phase 27b — CatBoost-MW + arp_pred (L16arp)")
    sentinel = CatBoostRegressor(iterations=MAX_ITER_CB, **CB_PARAMS)
    sentinel.fit(
        X_full[train_idx], y_full[train_idx],
        eval_set=(X_full[val_idx], y_full[val_idx]),
        early_stopping_rounds=EARLY_STOPPING_CB,
        verbose=False,
    )
    best_iter = sentinel.get_best_iteration()
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_full[val_idx]), 0.0)), 0.0)
    sentinel_val = rmsle(actual_full[val_idx], pred_va)
    fi = sentinel.get_feature_importance()
    arp_idx = feature_cols.index("arp_pred")
    arp_pct = float(fi[arp_idx] / fi.sum() * 100)
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: {fi[arp_idx]:.4f} ({arp_pct:.2f}% of total)")

    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_CB):
        params = {**CB_PARAMS, "random_seed": seed}
        m = CatBoostRegressor(iterations=int(best_iter * 1.05), **params)
        m.fit(X_full, y_full, verbose=False)
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        val_preds.append(pred_va)
        test_preds.append(pred_te)
    test_avg = np.mean(test_preds, axis=0)
    val_avg = np.mean(val_preds, axis=0)
    val_bag = rmsle(actual_full[val_idx], val_avg)
    print(f"  bagged val rmsle (2015_10): {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L16arp_catboost_mw")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "catboost_mw_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_pct": arp_pct,
    }


def run_xgboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx):
    banner("Phase 27c — XGBoost-MW + arp_pred (L17arp)")
    sanitized = [slug(c) for c in feature_cols]

    dtr = xgb.DMatrix(X_full[train_idx], label=y_full[train_idx], feature_names=sanitized)
    dva = xgb.DMatrix(X_full[val_idx], label=y_full[val_idx], feature_names=sanitized)
    sentinel = xgb.train(
        XGB_PARAMS, dtr,
        num_boost_round=MAX_ROUNDS_XGB,
        evals=[(dva, "val")],
        early_stopping_rounds=EARLY_STOPPING_XGB,
        verbose_eval=False,
    )
    best_iter = sentinel.best_iteration
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(dva, iteration_range=(0, best_iter + 1)), 0.0)), 0.0)
    sentinel_val = rmsle(actual_full[val_idx], pred_va)
    score = sentinel.get_score(importance_type="gain")
    total = sum(score.values())
    arp_imp = score.get("arp_pred", 0.0)
    arp_pct = float(arp_imp / total * 100) if total > 0 else 0.0
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: gain={arp_imp:.4f} ({arp_pct:.2f}% of total)")

    dfull = xgb.DMatrix(X_full, label=y_full, feature_names=sanitized)
    dtest = xgb.DMatrix(X_test, feature_names=sanitized)
    dval = xgb.DMatrix(X_full[val_idx], feature_names=sanitized)
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_XGB):
        params = {**XGB_PARAMS, "seed": seed}
        m = xgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(dval), 0.0)), 0.0)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(dtest), 0.0)), 0.0)
        val_preds.append(pred_va)
        test_preds.append(pred_te)
    test_avg = np.mean(test_preds, axis=0)
    val_avg = np.mean(val_preds, axis=0)
    val_bag = rmsle(actual_full[val_idx], val_avg)
    print(f"  bagged val rmsle (2015_10): {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L17arp_xgboost_mw")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "xgboost_mw_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_pct": arp_pct,
    }


def main():
    t_global = time.time()
    feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx = load_data()

    summary = {"n_features": len(feature_cols)}
    summary["lgbm_mw"] = run_lgbm(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx)
    summary["catboost_mw"] = run_catboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx)
    summary["xgboost_mw"] = run_xgboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids, train_idx, val_idx)

    banner("Sanity — Pearson vs cached non-arp MW versions")
    for arp_name, base_name in [
        ("L14arp_lgbm_mw", "L14_lgbm_mw"),
        ("L16arp_catboost_mw", "L16_catboost_mw"),
        ("L17arp_xgboost_mw", "L17_xgboost_mw"),
    ]:
        try:
            arp_pred = cached_pred(arp_name)
            base_pred = cached_pred(base_name)
            r = float(np.corrcoef(arp_pred, base_pred)[0, 1])
            print(f"  {arp_name:25s} vs {base_name:20s}  r={r:.5f}  "
                  f"mean diff={(arp_pred - base_pred).mean():+.2f}")
            summary[f"corr_{arp_name}_vs_{base_name}"] = r
        except Exception as e:
            print(f"  could not corr {arp_name} vs {base_name}: {e}")

    with open(OUT_MODELS / "mw_trio_arp.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner(f"Phase 27 done in {(time.time() - t_global)/60:.1f} min")


if __name__ == "__main__":
    main()
