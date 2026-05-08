"""Phase 18 — Proper customer-level 5-fold OOF for all 7 base models.

THE FOUNDATIONAL FIX. Until now, every "OOF" experiment we ran had subtle
leakage or used in-sample predictions. With true customer-grouped 5-fold
OOF, we can:
  1. Tell if changes improve things WITHOUT burning LB submissions
  2. Calibrate predictions (isotonic regression on OOF preds)
  3. Optimize ensemble weights (Nelder-Mead on OOF RMSLE)
  4. Train a meta-learner correctly (no train/test mismatch)

Splitting strategy
------------------
GroupKFold by UniqueID on the 8,360 train customers. Each customer goes to
exactly ONE fold. Critical because in the multi-window stack, the same
customer appears in 4 rows (one per cutoff) — random k-fold would leak
customer-level info across folds.

Per fold (k=0..4):
  v2 models (L7, L8, L10):
    - Train on real_features_v2 for 4 folds' customers (~6,688)
    - Predict on held-out 5th fold (~1,672 customers' v2 features)
  MW models (L14, L16, L17, L18):
    - Train on (held-out customers REMOVED from MW stack):
      synthetic windows for 4-fold customers + 2015_10 for 4-fold customers
      (~32k synthetic of 4-fold + ~6,688 real of 4-fold = ~38.7k rows)
    - Predict on held-out customers' 2015_10 rows (~1,672)

Output
------
artifacts/models/oof_preds.parquet:
  columns: UniqueID, actual_target, oof_l7, oof_l8, oof_l10, oof_l14,
           oof_l16, oof_l17, oof_l18, fold

Configuration
-------------
- 1 seed per model (no bagging) — keeps total compute manageable
- best_iter values from each model's saved sentinel results
- Single MLP fit (no 5-seed bag) at full iters
- Total expected compute: ~2 hours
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
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_FOLDS = 5

# Hardcoded best_iter from the original sentinel runs (saved JSONs)
# These were calibrated for similar train/val splits; using them avoids
# needing inner-CV for early stopping (which would add another hour).
BEST_ITER = {
    "L7_lgbm_v2": 600,           # L7 single-window LGBM (~600 was its best)
    "L8_catboost": 2000,          # L8 single-window CatBoost
    "L10_xgboost": 300,           # L10 single-window XGBoost
    "L14_lgbm_mw": 750,           # L14 MW LGBM (713 in sentinel, *1.05)
    "L16_catboost_mw": 1600,      # L16 MW CatBoost (1524 *1.05)
    "L17_xgboost_mw": 304,        # L17 MW XGBoost (290 *1.05)
}

LGBM_PARAMS = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.015, "num_leaves": 31, "max_depth": -1,
    "min_child_samples": 30, "feature_fraction": 0.9,
    "bagging_fraction": 0.9, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 0.1, "verbose": -1, "seed": SEED,
}
CB_PARAMS = {
    "loss_function": "RMSE", "learning_rate": 0.03,
    "depth": 6, "l2_leaf_reg": 3.0, "min_data_in_leaf": 20,
    "subsample": 0.85, "rsm": 0.85, "border_count": 254,
    "verbose": 0, "random_seed": SEED, "thread_count": -1,
    "bootstrap_type": "Bernoulli",
}
XGB_PARAMS = {
    "objective": "reg:squarederror", "eval_metric": "rmse",
    "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 5,
    "subsample": 0.85, "colsample_bytree": 0.85,
    "reg_alpha": 0.1, "reg_lambda": 1.0,
    "tree_method": "hist", "device": "cpu", "seed": SEED, "verbosity": 0,
}
MLP_PARAMS = {
    "hidden_layer_sizes": (256, 128), "activation": "relu", "solver": "adam",
    "alpha": 1e-3, "batch_size": 256, "learning_rate_init": 1e-3,
    "max_iter": 50,                # fixed iters — avoid customer-leakage early stopping
    "early_stopping": False,       # default 15% val carves out same-customer rows
    "tol": 1e-5, "verbose": False,
    "random_state": SEED,
}


def slug(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


def fit_lgbm(X_tr, y_tr, X_va, n_iter, sanitized):
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
    m = lgb.train(LGBM_PARAMS, dtr, num_boost_round=n_iter)
    pred_log = np.maximum(m.predict(X_va), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def fit_catboost(X_tr, y_tr, X_va, n_iter):
    m = CatBoostRegressor(iterations=n_iter, **CB_PARAMS)
    m.fit(X_tr, y_tr, verbose=False)
    pred_log = np.maximum(m.predict(X_va), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def fit_xgboost(X_tr, y_tr, X_va, n_iter, sanitized):
    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=sanitized)
    dva = xgb.DMatrix(X_va, feature_names=sanitized)
    m = xgb.train(XGB_PARAMS, dtr, num_boost_round=n_iter)
    pred_log = np.maximum(m.predict(dva), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def fit_mlp(X_tr, y_tr, X_va):
    qt = QuantileTransformer(
        n_quantiles=1000, output_distribution="normal",
        subsample=20_000, random_state=SEED,
    )
    X_tr_t = qt.fit_transform(X_tr).astype(np.float32)
    X_va_t = qt.transform(X_va).astype(np.float32)
    m = MLPRegressor(**MLP_PARAMS)
    m.fit(X_tr_t, y_tr)
    pred_log = np.maximum(m.predict(X_va_t), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def main():
    banner("Phase 18 — Proper customer-level 5-fold OOF")
    overall_start = time.time()

    # ---- Load data ----
    data = load_all()
    train_df = data["train"]
    train_ids = train_df["UniqueID"].tolist()
    train_id_set = set(train_ids)

    real_v2 = pd.read_parquet(OUT_FEATURES / "real_features_v2.parquet")
    real_v2_train = real_v2[real_v2["UniqueID"].isin(train_id_set)].copy()
    real_v2_train = real_v2_train.merge(train_df, on="UniqueID")

    mw_train = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")

    v2_features = [c for c in real_v2.columns if c != "UniqueID"]
    mw_features = [
        c for c in mw_train.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]

    print(f"  v2 train customers : {len(real_v2_train)}", flush=True)
    print(f"  MW train rows      : {len(mw_train)}", flush=True)
    print(f"  v2 features        : {len(v2_features)}", flush=True)
    print(f"  MW features        : {len(mw_features)}", flush=True)

    # ---- 5-fold split by customer ----
    # Use GroupKFold on UniqueID. Set up by customer order.
    customer_arr = real_v2_train["UniqueID"].to_numpy()
    fold_assignment = np.full(len(real_v2_train), -1, dtype=np.int8)
    gkf = GroupKFold(n_splits=N_FOLDS)
    for fold, (_, va_idx) in enumerate(
        gkf.split(real_v2_train, groups=customer_arr)
    ):
        fold_assignment[va_idx] = fold
    assert (fold_assignment >= 0).all(), "fold assignment incomplete"
    real_v2_train["fold"] = fold_assignment

    # OOF storage — pre-allocated numpy arrays for fast indexed assignment
    n_customers = len(real_v2_train)
    oof_arrays = {col: np.full(n_customers, np.nan, dtype=np.float64)
                  for col in ["oof_l7", "oof_l8", "oof_l10", "oof_l14",
                              "oof_l16", "oof_l17", "oof_l18"]}
    # Map: UniqueID -> position in real_v2_train
    uid_to_pos = {uid: i for i, uid in enumerate(real_v2_train["UniqueID"].to_numpy())}

    # Pre-compute v2 arrays
    X_v2_full = real_v2_train[v2_features].to_numpy(dtype=np.float64)
    y_v2_full = np.log1p(
        real_v2_train["next_3m_txn_count"].to_numpy(dtype=np.float64)
    )
    actual_v2 = real_v2_train["next_3m_txn_count"].to_numpy()
    sanitized_v2 = [slug(c) for c in v2_features]

    # Pre-compute MW arrays + mask of train customers in MW
    mw_train_uid = mw_train["UniqueID"].to_numpy()
    mw_window = mw_train["window_label"].to_numpy()
    X_mw_full = mw_train[mw_features].to_numpy(dtype=np.float64)
    y_mw_full = np.log1p(
        mw_train["next_3m_txn_count"].to_numpy(dtype=np.float64)
    )
    actual_mw = mw_train["next_3m_txn_count"].to_numpy()
    sanitized_mw = [slug(c) for c in mw_features]

    # Each MW row: which fold does its customer belong to? -1 if not in train (synthetic-only)
    uid_to_fold = dict(zip(real_v2_train["UniqueID"], fold_assignment))
    mw_fold = np.array(
        [uid_to_fold.get(uid, -1) for uid in mw_train_uid], dtype=np.int8
    )

    # ---- 5 folds ----
    for fold in range(N_FOLDS):
        banner(f"FOLD {fold} of {N_FOLDS}")
        t_fold = time.time()

        # v2 split
        v2_tr_mask = real_v2_train["fold"].to_numpy() != fold
        v2_va_mask = real_v2_train["fold"].to_numpy() == fold
        n_tr_v2 = v2_tr_mask.sum()
        n_va_v2 = v2_va_mask.sum()
        print(f"  v2: train={n_tr_v2} held-out={n_va_v2}", flush=True)

        X_v2_tr = X_v2_full[v2_tr_mask]
        y_v2_tr = y_v2_full[v2_tr_mask]
        X_v2_va = X_v2_full[v2_va_mask]
        va_uids = real_v2_train.loc[v2_va_mask, "UniqueID"].to_numpy()

        # ---- L7: LGBM v2 ----
        t0 = time.time()
        oof = fit_lgbm(X_v2_tr, y_v2_tr, X_v2_va, BEST_ITER["L7_lgbm_v2"], sanitized_v2)
        print(f"  L7  LGBM-v2     fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_v2[v2_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids])
        oof_arrays["oof_l7"][positions] = oof

        # ---- L8: CatBoost v2 ----
        t0 = time.time()
        oof = fit_catboost(X_v2_tr, y_v2_tr, X_v2_va, BEST_ITER["L8_catboost"])
        print(f"  L8  CatBoost-v2 fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_v2[v2_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids])
        oof_arrays["oof_l8"][positions] = oof

        # ---- L10: XGBoost v2 ----
        t0 = time.time()
        oof = fit_xgboost(X_v2_tr, y_v2_tr, X_v2_va, BEST_ITER["L10_xgboost"], sanitized_v2)
        print(f"  L10 XGBoost-v2  fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_v2[v2_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids])
        oof_arrays["oof_l10"][positions] = oof

        # MW split: train rows = NOT (held-out fold customers in 2015_10)
        # Synthetic rows for held-out fold customers should ALSO be excluded
        # (their target window doesn't contain test target, but customer-level
        # leakage still matters for OOF integrity — model has seen the customer
        # before predicting them).
        mw_tr_mask = (mw_fold != fold)  # keep all rows where customer not in held-out fold
        mw_va_mask = (mw_fold == fold) & (mw_window == "2015_10")  # held-out, real labels only
        n_tr_mw = mw_tr_mask.sum()
        n_va_mw = mw_va_mask.sum()
        print(f"  MW: train={n_tr_mw} held-out={n_va_mw} (2015_10 only)", flush=True)

        X_mw_tr = X_mw_full[mw_tr_mask]
        y_mw_tr = y_mw_full[mw_tr_mask]
        X_mw_va = X_mw_full[mw_va_mask]
        va_uids_mw = mw_train_uid[mw_va_mask]

        # ---- L14: LGBM MW ----
        t0 = time.time()
        oof = fit_lgbm(X_mw_tr, y_mw_tr, X_mw_va, BEST_ITER["L14_lgbm_mw"], sanitized_mw)
        print(f"  L14 LGBM-MW     fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_mw[mw_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids_mw])
        oof_arrays["oof_l14"][positions] = oof

        # ---- L16: CatBoost MW ----
        t0 = time.time()
        oof = fit_catboost(X_mw_tr, y_mw_tr, X_mw_va, BEST_ITER["L16_catboost_mw"])
        print(f"  L16 CatBoost-MW fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_mw[mw_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids_mw])
        oof_arrays["oof_l16"][positions] = oof

        # ---- L17: XGBoost MW ----
        t0 = time.time()
        oof = fit_xgboost(X_mw_tr, y_mw_tr, X_mw_va, BEST_ITER["L17_xgboost_mw"], sanitized_mw)
        print(f"  L17 XGBoost-MW  fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_mw[mw_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids_mw])
        oof_arrays["oof_l17"][positions] = oof

        # ---- L18: MLP MW ----
        t0 = time.time()
        oof = fit_mlp(X_mw_tr, y_mw_tr, X_mw_va)
        print(f"  L18 MLP-MW      fit={time.time()-t0:5.1f}s  "
              f"rmsle={rmsle(actual_mw[mw_va_mask], oof):.5f}", flush=True)
        positions = np.array([uid_to_pos[u] for u in va_uids_mw])
        oof_arrays["oof_l18"][positions] = oof

        print(f"  fold {fold} total: {time.time()-t_fold:.1f}s "
              f"(elapsed total {time.time()-overall_start:.1f}s)", flush=True)

    # ---- Build DataFrame from OOF arrays ----
    banner("Saving OOF predictions")
    oof_preds = pd.DataFrame({
        "UniqueID": real_v2_train["UniqueID"].to_numpy(),
        "actual_target": real_v2_train["next_3m_txn_count"].to_numpy(),
        "fold": fold_assignment,
        **oof_arrays,
    })
    out_path = OUT_MODELS / "oof_preds.parquet"
    oof_preds.to_parquet(out_path)
    print(f"  → saved {out_path.name}  shape={oof_preds.shape}", flush=True)
    n_complete = oof_preds[
        ["oof_l7", "oof_l8", "oof_l10", "oof_l14", "oof_l16", "oof_l17", "oof_l18"]
    ].notna().all(axis=1).sum()
    print(f"  customers with full 7-model OOF: {n_complete} / {len(oof_preds)}", flush=True)

    # ---- Per-model OOF RMSLE ----
    banner("Per-model OOF RMSLE (use these as honest LB estimates)")
    summary = {"per_model_oof_rmsle": {}, "ensemble_oof_rmsle": {}}
    actual = oof_preds["actual_target"].to_numpy()
    for col, name in [
        ("oof_l7", "L7_lgbm_v2"), ("oof_l8", "L8_catboost"), ("oof_l10", "L10_xgboost"),
        ("oof_l14", "L14_lgbm_mw"), ("oof_l16", "L16_catboost_mw"),
        ("oof_l17", "L17_xgboost_mw"), ("oof_l18", "L18_mlp_mw"),
    ]:
        preds = oof_preds[col].to_numpy()
        valid = ~np.isnan(preds)
        if valid.any():
            r = rmsle(actual[valid], preds[valid])
            summary["per_model_oof_rmsle"][name] = float(r)
            print(f"  {name:20s}: {r:.5f}  (n={valid.sum()})", flush=True)

    # ---- E27 OOF RMSLE ----
    banner("E27 OOF RMSLE (THE NUMBER THAT MATTERS)")
    pred_cols = ["oof_l7", "oof_l8", "oof_l10", "oof_l14", "oof_l16", "oof_l17", "oof_l18"]
    full_oof = oof_preds[pred_cols].notna().all(axis=1).to_numpy()
    sub = oof_preds.loc[full_oof].reset_index(drop=True)
    sub_actual = sub["actual_target"].to_numpy()
    v2_trio = (sub["oof_l7"].to_numpy() + sub["oof_l8"].to_numpy() + sub["oof_l10"].to_numpy()) / 3.0
    mw_quad = (sub["oof_l14"].to_numpy() + sub["oof_l16"].to_numpy()
               + sub["oof_l17"].to_numpy() + sub["oof_l18"].to_numpy()) / 4.0
    e27_oof = 0.5 * v2_trio + 0.5 * mw_quad
    e27_rmsle = rmsle(sub_actual, e27_oof)
    summary["ensemble_oof_rmsle"]["E27_balanced_w_mlp"] = float(e27_rmsle)
    print(f"  E27 OOF RMSLE       : {e27_rmsle:.5f}", flush=True)
    print(f"  E27 actual LB       : 0.37832", flush=True)
    print(f"  OOF→LB gap          : {e27_rmsle - 0.37832:+.5f}", flush=True)
    print(f"  (small gap ⇒ honest val signal; big gap ⇒ either overfit train", flush=True)
    print(f"   or test set has different distribution)", flush=True)

    # E22 (no MLP) for reference
    mw_trio = (sub["oof_l14"].to_numpy() + sub["oof_l16"].to_numpy() + sub["oof_l17"].to_numpy()) / 3.0
    e22_oof = 0.5 * v2_trio + 0.5 * mw_trio
    e22_rmsle = rmsle(sub_actual, e22_oof)
    summary["ensemble_oof_rmsle"]["E22_v2_mw_balanced"] = float(e22_rmsle)
    print(f"  E22 OOF RMSLE       : {e22_rmsle:.5f}  (LB 0.3797 — gap {e22_rmsle - 0.3797:+.5f})", flush=True)

    # ---- Save summary ----
    summary["n_full_oof_customers"] = int(full_oof.sum())
    summary["total_runtime_min"] = (time.time() - overall_start) / 60
    with open(OUT_MODELS / "oof_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Total runtime: {summary['total_runtime_min']:.1f} min", flush=True)
    banner("Done. Use artifacts/models/oof_preds.parquet for downstream tuning.")


if __name__ == "__main__":
    main()
