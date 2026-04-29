"""Phase 6 — Stacked ensemble with Ridge meta-learner on OOF predictions.

For each base model (LGBM-L2, CatBoost-L2, XGBoost-L2, Tweedie-LGBM):
  - Run 5-fold CV on v2 features, collecting out-of-fold (OOF) predictions
    for every train customer.
  - Refit on full train data; predict on test (per-fold averaged).

Meta-learner:
  - Ridge regression on the 4 OOF prediction columns → log1p target.
  - Optimal weight discovered automatically; can include negative weights
    if a model's prediction is anti-correlated in some sub-region.
  - Apply Ridge to test-time stacked features.

Outputs:
  artifacts/models/stacking_oof.parquet
  artifacts/submissions/E8_stacked__raw_local.csv
  artifacts/submissions/E8_stacked__log1p_zindi.csv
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
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5

# Reuse the tuned configs from earlier phases
LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.015,
    "num_leaves": 31,
    "min_child_samples": 30,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": SEED,
}
TWEEDIE_PARAMS = {**LGBM_PARAMS, "objective": "tweedie", "tweedie_variance_power": 1.5}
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
    "seed": SEED,
    "verbosity": 0,
}

MAX_ROUNDS = 6000
EARLY_STOPPING = 150


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def cv_lgbm(
    X_full, y_full, X_test, sanitized, kf, params, name, log_target=True
):
    """5-fold CV training. Returns (oof_preds_count_space, test_preds_count_space)."""
    oof = np.zeros(len(X_full))
    test_preds = []
    fold_iters = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_full), 1):
        p = {**params, "seed": SEED + fold}
        if "feature_fraction_seed" in {*p}: pass
        p["feature_fraction_seed"] = SEED + fold
        p["bagging_seed"] = SEED + fold
        dtr = lgb.Dataset(X_full[tr_idx], label=y_full[tr_idx], feature_name=sanitized)
        dva = lgb.Dataset(X_full[va_idx], label=y_full[va_idx], reference=dtr, feature_name=sanitized)
        m = lgb.train(
            p, dtr, num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        bi = m.best_iteration
        fold_iters.append(bi)
        if log_target:
            oof[va_idx] = np.maximum(np.expm1(np.maximum(m.predict(X_full[va_idx], num_iteration=bi), 0.0)), 0.0)
            test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_test, num_iteration=bi), 0.0)), 0.0))
        else:
            oof[va_idx] = np.maximum(m.predict(X_full[va_idx], num_iteration=bi), 0.0)
            test_preds.append(np.maximum(m.predict(X_test, num_iteration=bi), 0.0))
        print(f"    [{name}] fold {fold}: best_iter={bi}, oof_rmsle={rmsle(np.expm1(y_full[va_idx]) if log_target else y_full[va_idx], oof[va_idx]):.5f}")
    return oof, np.mean(test_preds, axis=0), fold_iters


def cv_cb(X_full, y_full, X_test, kf, params, name):
    """5-fold CV for CatBoost (log target)."""
    oof = np.zeros(len(X_full))
    test_preds = []
    fold_iters = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_full), 1):
        p = {**params, "random_seed": SEED + fold}
        m = CatBoostRegressor(iterations=MAX_ROUNDS, **p)
        m.fit(X_full[tr_idx], y_full[tr_idx], eval_set=(X_full[va_idx], y_full[va_idx]),
              early_stopping_rounds=EARLY_STOPPING, verbose=False)
        bi = m.get_best_iteration()
        fold_iters.append(bi)
        oof[va_idx] = np.maximum(np.expm1(np.maximum(m.predict(X_full[va_idx]), 0.0)), 0.0)
        test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0))
        print(f"    [{name}] fold {fold}: best_iter={bi}, oof_rmsle={rmsle(np.expm1(y_full[va_idx]), oof[va_idx]):.5f}")
    return oof, np.mean(test_preds, axis=0), fold_iters


def cv_xgb(X_full, y_full, X_test, sanitized, kf, params, name):
    """5-fold CV for XGBoost (log target)."""
    oof = np.zeros(len(X_full))
    test_preds = []
    fold_iters = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_full), 1):
        p = {**params, "seed": SEED + fold}
        dtr = xgb.DMatrix(X_full[tr_idx], label=y_full[tr_idx], feature_names=sanitized)
        dva = xgb.DMatrix(X_full[va_idx], label=y_full[va_idx], feature_names=sanitized)
        dte = xgb.DMatrix(X_test, feature_names=sanitized)
        m = xgb.train(p, dtr, num_boost_round=MAX_ROUNDS, evals=[(dva, "val")],
                      early_stopping_rounds=EARLY_STOPPING, verbose_eval=False)
        bi = m.best_iteration
        fold_iters.append(bi)
        oof[va_idx] = np.maximum(np.expm1(np.maximum(m.predict(dva, iteration_range=(0, bi + 1)), 0.0)), 0.0)
        test_preds.append(np.maximum(np.expm1(np.maximum(m.predict(dte, iteration_range=(0, bi + 1)), 0.0)), 0.0))
        print(f"    [{name}] fold {fold}: best_iter={bi}, oof_rmsle={rmsle(np.expm1(y_full[va_idx]), oof[va_idx]):.5f}")
    return oof, np.mean(test_preds, axis=0), fold_iters


def main() -> None:
    banner("Phase 6 — Stacked ensemble with Ridge meta-learner")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v2.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    sanitized = [slug(c) for c in feature_cols]

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_log = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    y_raw = real_train["next_3m_txn_count"].to_numpy(dtype=np.float64)
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)
    print(f"  train: {len(real_train)}, test: {len(real_test)}, features: {len(feature_cols)}")

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # ===== Base model 1: LGBM L2-on-log =====
    banner("Base 1 — LightGBM L2 on log1p target")
    t0 = time.time()
    oof_lgbm, test_lgbm, _ = cv_lgbm(X_full, y_log, X_test, sanitized, kf, LGBM_PARAMS, "lgbm")
    print(f"  total OOF RMSLE: {rmsle(y_raw, oof_lgbm):.5f}  [{time.time()-t0:.0f}s]")

    # ===== Base model 2: CatBoost L2-on-log =====
    banner("Base 2 — CatBoost L2 on log1p target")
    t0 = time.time()
    oof_cb, test_cb, _ = cv_cb(X_full, y_log, X_test, kf, CB_PARAMS, "catboost")
    print(f"  total OOF RMSLE: {rmsle(y_raw, oof_cb):.5f}  [{time.time()-t0:.0f}s]")

    # ===== Base model 3: XGBoost L2-on-log =====
    banner("Base 3 — XGBoost L2 on log1p target")
    t0 = time.time()
    oof_xgb, test_xgb, _ = cv_xgb(X_full, y_log, X_test, sanitized, kf, XGB_PARAMS, "xgb")
    print(f"  total OOF RMSLE: {rmsle(y_raw, oof_xgb):.5f}  [{time.time()-t0:.0f}s]")

    # ===== Base model 4: Tweedie LGBM =====
    banner("Base 4 — Tweedie LGBM (raw target)")
    t0 = time.time()
    oof_tw, test_tw, _ = cv_lgbm(X_full, y_raw, X_test, sanitized, kf, TWEEDIE_PARAMS, "tweedie", log_target=False)
    print(f"  total OOF RMSLE: {rmsle(y_raw, oof_tw):.5f}  [{time.time()-t0:.0f}s]")

    # ===== Save OOF for inspection =====
    oof_df = pd.DataFrame(
        {
            "UniqueID": real_train["UniqueID"].to_numpy(),
            "actual": y_raw,
            "lgbm_oof": oof_lgbm,
            "cb_oof": oof_cb,
            "xgb_oof": oof_xgb,
            "tweedie_oof": oof_tw,
        }
    )
    oof_df.to_parquet(OUT_MODELS / "stacking_oof.parquet")

    # ===== Meta-learner: Ridge on log1p OOF -> log1p target =====
    banner("Meta — Ridge on log1p(OOF) → log1p(target)")
    Z = np.column_stack([np.log1p(oof_lgbm), np.log1p(oof_cb), np.log1p(oof_xgb), np.log1p(oof_tw)])
    Z_test = np.column_stack([np.log1p(test_lgbm), np.log1p(test_cb), np.log1p(test_xgb), np.log1p(test_tw)])

    # Try several alphas via RidgeCV
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 25), fit_intercept=True)
    ridge.fit(Z, y_log)
    coef = ridge.coef_
    intercept = ridge.intercept_
    print(f"  Ridge alpha (CV-selected): {ridge.alpha_:.4f}")
    print(f"  Ridge intercept          : {intercept:.5f}")
    print(f"  Ridge coefficients       : lgbm={coef[0]:.4f}, cb={coef[1]:.4f}, xgb={coef[2]:.4f}, tweedie={coef[3]:.4f}")
    print(f"  (sum of coefs = {coef.sum():.4f}; close to 1.0 means similar to plain averaging)")

    # OOF predictions from meta
    meta_oof_log = ridge.predict(Z)
    meta_oof = np.maximum(np.expm1(np.maximum(meta_oof_log, 0.0)), 0.0)
    meta_oof_rmsle = rmsle(y_raw, meta_oof)
    print(f"  Meta OOF RMSLE           : {meta_oof_rmsle:.5f}")

    # Compare to simple averages
    simple_3way = (oof_lgbm + oof_cb + oof_xgb) / 3.0
    simple_4way = (oof_lgbm + oof_cb + oof_xgb + oof_tw) / 4.0
    print(f"  simple avg 3-way (no Tweedie) RMSLE: {rmsle(y_raw, simple_3way):.5f}")
    print(f"  simple avg 4-way RMSLE              : {rmsle(y_raw, simple_4way):.5f}")
    print(f"  best single OOF (LGBM)              : {rmsle(y_raw, oof_lgbm):.5f}")

    # ===== Stacked test predictions =====
    test_meta_log = ridge.predict(Z_test)
    test_meta = np.maximum(np.expm1(np.maximum(test_meta_log, 0.0)), 0.0)
    print(f"\n  test pred stats: min={test_meta.min():.2f} max={test_meta.max():.2f} "
          f"mean={test_meta.mean():.2f} median={np.median(test_meta):.2f}")

    paths = make_submission(test_ids, test_meta, "E8_stacked")

    summary = {
        "n_folds": N_FOLDS,
        "base_oof_rmsle": {
            "lgbm": float(rmsle(y_raw, oof_lgbm)),
            "catboost": float(rmsle(y_raw, oof_cb)),
            "xgboost": float(rmsle(y_raw, oof_xgb)),
            "tweedie": float(rmsle(y_raw, oof_tw)),
        },
        "ridge_alpha": float(ridge.alpha_),
        "ridge_intercept": float(intercept),
        "ridge_coef": {"lgbm": float(coef[0]), "cb": float(coef[1]), "xgb": float(coef[2]), "tweedie": float(coef[3])},
        "meta_oof_rmsle": float(meta_oof_rmsle),
        "simple_avg_3way_rmsle": float(rmsle(y_raw, simple_3way)),
        "simple_avg_4way_rmsle": float(rmsle(y_raw, simple_4way)),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "stacking.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 6 stacking summary")
    print(f"  Meta OOF RMSLE        : {meta_oof_rmsle:.5f}")
    print(f"  Simple avg 3-way OOF  : {rmsle(y_raw, simple_3way):.5f}")
    print(f"  Best single (LGBM)    : {rmsle(y_raw, oof_lgbm):.5f}")
    print(f"  Projected public LB   : ~{meta_oof_rmsle + 0.005:.4f}  (assuming OOF→LB gap similar to L7)")
    print(f"  Top 25 cutoff         : 0.379")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
