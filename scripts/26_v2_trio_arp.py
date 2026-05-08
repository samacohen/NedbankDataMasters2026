"""Phase 26 — Retrain v2 trio (LGBM/CatBoost/XGBoost) with arp_pred feature.

Loads real_features_v2.parquet and merges arp_pred from arp_features.parquet
(at cutoff 2015-10-31). Feature count goes from 463 → 464.

Mirrors 04g/04h/04j exactly except:
  - One extra feature (arp_pred at end of column order)
  - Output filenames suffixed `_arp` (L7arp, L8arp, L10arp)
  - Sentinel uses SEED=42 random 80/20 (same split as 04g/h/j) so val
    RMSLE is comparable to the cached versions

Sanity check at the end: print Pearson correlation between L*arp test preds
and the cached L* test preds. If correlation is >0.99, the AR(p) feature
isn't doing much (worst case = identical to E27).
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
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_SUBS = ROOT / "artifacts" / "submissions"

SEED = 42
TRAIN_VAL_SPLIT = 0.80
N_SEEDS_LGBM = 7
N_SEEDS_CB = 5
N_SEEDS_XGB = 5
MAX_ROUNDS_LGBM = 8000
EARLY_STOPPING_LGBM = 200
MAX_ITER_CB = 6000
EARLY_STOPPING_CB = 200
MAX_ROUNDS_XGB = 8000
EARLY_STOPPING_XGB = 200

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


def load_data() -> tuple:
    data = load_all()
    train_df = data["train"].copy()
    test_df = data["test"].copy()
    train_df["UniqueID"] = train_df["UniqueID"].astype(str)
    test_df["UniqueID"] = test_df["UniqueID"].astype(str)
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v2.parquet")
    real["UniqueID"] = real["UniqueID"].astype(str)

    arp = pd.read_parquet(OUT_FEATURES / "arp_features.parquet")
    arp = arp[(arp["cutoff_year"] == 2015) & (arp["cutoff_month"] == 10)][
        ["UniqueID", "arp_pred"]
    ].copy()
    arp["UniqueID"] = arp["UniqueID"].astype(str)
    print(f"  arp_pred coverage: {arp['UniqueID'].nunique()} customers")

    real_arp = real.merge(arp, on="UniqueID", how="left")
    n_missing = real_arp["arp_pred"].isna().sum()
    if n_missing > 0:
        print(f"  WARN: {n_missing} customers missing arp_pred → filling with median")
        real_arp["arp_pred"] = real_arp["arp_pred"].fillna(real_arp["arp_pred"].median())
    print(f"  feature parquet shape: {real_arp.shape}")

    feature_cols = [c for c in real_arp.columns if c != "UniqueID"]
    print(f"  feature count: {len(feature_cols)} (was 463, now +arp_pred)")
    assert "arp_pred" in feature_cols, "arp_pred column missing"

    real_train = real_arp[real_arp["UniqueID"].isin(train_ids)].merge(
        train_df, on="UniqueID"
    )
    real_test = (
        real_arp[real_arp["UniqueID"].isin(test_ids)]
        .set_index("UniqueID")
        .reindex(test_ids)
        .reset_index()
    )

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    return (
        feature_cols, X_full, y_full, actual_full, X_test,
        train_ids, test_ids,
    )


def get_split(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_rows)
    n_split = int(n_rows * TRAIN_VAL_SPLIT)
    return perm[:n_split], perm[n_split:]


def cached_pred(name: str) -> np.ndarray:
    df = pd.read_csv(OUT_SUBS / f"{name}__raw_local.csv")
    return df["next_3m_txn_count"].to_numpy()


# ============================================================
# LGBM
# ============================================================
def run_lgbm(feature_cols, X_full, y_full, actual_full, X_test, test_ids):
    banner("Phase 26a — LGBM v2 + arp_pred (L7arp)")
    sanitized = [slug(c) for c in feature_cols]
    train_idx, val_idx = get_split(len(X_full))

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
    arp_imp = sentinel.feature_importance(importance_type="gain")[
        sanitized.index("arp_pred")
    ]
    arp_imp_pct = arp_imp / sentinel.feature_importance(importance_type="gain").sum() * 100
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: gain={arp_imp:.1f} ({arp_imp_pct:.2f}% of total)")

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
    print(f"  bagged in-bag val rmsle: {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L7arp_lgbm_v2")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "lgbm_v2_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_gain": float(arp_imp),
        "arp_importance_pct": float(arp_imp_pct),
        "test_pred_mean": float(test_avg.mean()),
        "test_pred_max": float(test_avg.max()),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }


# ============================================================
# CatBoost
# ============================================================
def run_catboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids):
    banner("Phase 26b — CatBoost v2 + arp_pred (L8arp)")
    train_idx, val_idx = get_split(len(X_full))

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
    arp_imp_pct = float(fi[arp_idx] / fi.sum() * 100)
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: {fi[arp_idx]:.4f} ({arp_imp_pct:.2f}% of total)")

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
    print(f"  bagged in-bag val rmsle: {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L8arp_catboost")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "catboost_v2_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_pct": arp_imp_pct,
        "test_pred_mean": float(test_avg.mean()),
        "test_pred_max": float(test_avg.max()),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }


# ============================================================
# XGBoost
# ============================================================
def run_xgboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids):
    banner("Phase 26c — XGBoost v2 + arp_pred (L10arp)")
    sanitized = [slug(c) for c in feature_cols]
    train_idx, val_idx = get_split(len(X_full))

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
    arp_imp_pct = float(arp_imp / total * 100) if total > 0 else 0.0
    print(f"  sentinel best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  arp_pred importance: gain={arp_imp:.4f} ({arp_imp_pct:.2f}% of total)")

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
    print(f"  bagged in-bag val rmsle: {val_bag:.5f}")
    print(f"  test pred: min={test_avg.min():.2f} max={test_avg.max():.2f} mean={test_avg.mean():.2f}")

    paths = make_submission(test_ids, test_avg, "L10arp_xgboost")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_avg}).to_csv(
        OUT_MODELS / "xgboost_v2_arp_test_preds.csv", index=False
    )
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "arp_importance_pct": arp_imp_pct,
        "test_pred_mean": float(test_avg.mean()),
        "test_pred_max": float(test_avg.max()),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }


def main():
    t_global = time.time()
    feature_cols, X_full, y_full, actual_full, X_test, train_ids, test_ids = load_data()

    summary = {"n_features": len(feature_cols)}

    summary["lgbm"] = run_lgbm(feature_cols, X_full, y_full, actual_full, X_test, test_ids)
    summary["catboost"] = run_catboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids)
    summary["xgboost"] = run_xgboost(feature_cols, X_full, y_full, actual_full, X_test, test_ids)

    banner("Sanity — Pearson vs cached non-arp versions")
    for arp_name, base_name in [
        ("L7arp_lgbm_v2", "L7_lgbm_v2"),
        ("L8arp_catboost", "L8_catboost"),
        ("L10arp_xgboost", "L10_xgboost"),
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

    with open(OUT_MODELS / "v2_trio_arp.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner(f"Phase 26 done in {(time.time() - t_global)/60:.1f} min")
    print("  artifacts: L7arp/L8arp/L10arp test preds in artifacts/submissions/")


if __name__ == "__main__":
    main()
