"""Phase 17 — OOF stacking with LGBM meta-learner (E60).

The lean OOF approach: sentinel fits ALREADY produce held-out predictions on
the 2015_10 window (model trains on 2015_01/04/07, predicts 2015_10 with real
labels). Those sentinel predictions ARE OOF — we just never saved them.

Re-runs sentinels for L14/L16/L17/L18, captures their predictions on the
8,355 train customers in the 2015_10 window. That's the OOF training data
for a meta-learner.

Meta-learner: LGBM with simple recipe. Captures non-linear blends between
the 4 MW models that simple averaging can't. Trained with 5-fold CV on the
8,355 OOF rows for honest val signal.

Final test prediction:
    0.5 * v2_trio_avg(L7, L8, L10)            # unchanged from E27
  + 0.5 * meta_predict(L14_test, L16_test, L17_test, L18_test)

Hypothesis: if meta finds a smarter MW blend than simple average, the
overall ensemble improves. If meta just learns "average them equally",
result == E27.

Outputs:
    artifacts/submissions/E60_oof_stack__*.csv
    artifacts/models/oof_stacking.json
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
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42

# ---- Base model params (mirror their original recipes) ----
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
    "max_iter": 80,                # capped tighter for OOF speed
    "early_stopping": True, "validation_fraction": 0.15,
    "n_iter_no_change": 15, "tol": 1e-5, "verbose": False,
    "random_state": SEED,
}

# ---- Meta-learner (small LGBM) ----
META_PARAMS = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.02, "num_leaves": 7, "max_depth": 3,
    "min_child_samples": 50, "feature_fraction": 1.0,
    "bagging_fraction": 1.0, "lambda_l1": 0.1, "lambda_l2": 0.1,
    "verbose": -1, "seed": SEED,
}


def slug(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


# Use the best_iter values found by the original sentinel runs (saved in
# artifacts/models/*_multiwindow.json). The original sentinels used the SAME
# train/val split (early 3 cutoffs / 2015_10) we're using here for OOF, so
# best_iter is already calibrated for this exact training distribution.
BEST_ITER = {"lgbm": 713, "catboost": 1524, "xgboost": 290}


def get_oof_lgbm(X_tr, y_tr, X_va, sanitized):
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
    m = lgb.train(LGBM_PARAMS, dtr, num_boost_round=BEST_ITER["lgbm"])
    pred_log = np.maximum(m.predict(X_va), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def get_oof_catboost(X_tr, y_tr, X_va):
    m = CatBoostRegressor(iterations=BEST_ITER["catboost"], **CB_PARAMS)
    m.fit(X_tr, y_tr, verbose=False)
    pred_log = np.maximum(m.predict(X_va), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def get_oof_xgboost(X_tr, y_tr, X_va, sanitized):
    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=sanitized)
    dva = xgb.DMatrix(X_va, feature_names=sanitized)
    m = xgb.train(XGB_PARAMS, dtr, num_boost_round=BEST_ITER["xgboost"])
    pred_log = np.maximum(m.predict(dva), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def get_oof_mlp(X_tr, y_tr, X_va):
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=20_000, random_state=SEED)
    X_tr_t = qt.fit_transform(X_tr).astype(np.float32)
    X_va_t = qt.transform(X_va).astype(np.float32)
    m = MLPRegressor(**MLP_PARAMS)
    m.fit(X_tr_t, y_tr)
    pred_log = np.maximum(m.predict(X_va_t), 0.0)
    return np.maximum(np.expm1(pred_log), 0.0)


def main():
    banner("Phase 17 — OOF stacking with LGBM meta-learner (E60)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    sanitized = [slug(c) for c in feature_cols]
    test_ids = test_feats["UniqueID"].astype(str).tolist()

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    X_train = train_stack[feature_cols].iloc[train_idx].to_numpy(dtype=np.float64)
    y_train = np.log1p(train_stack["next_3m_txn_count"].iloc[train_idx].to_numpy(dtype=np.float64))

    X_val = train_stack[feature_cols].iloc[val_idx].to_numpy(dtype=np.float64)
    y_val_actual = train_stack["next_3m_txn_count"].iloc[val_idx].to_numpy()

    print(f"  train rows (early 3 cutoffs)  : {len(train_idx)}", flush=True)
    print(f"  val rows (2015_10 = OOF target): {len(val_idx)}", flush=True)
    print(f"  features                      : {len(feature_cols)}", flush=True)

    # ---- Generate OOF predictions per base model ----
    banner("Stage 1 — OOF predictions on 2015_10 (sentinel re-fits)")

    t_start = time.time()

    print("[L14] LGBM-MW sentinel...", flush=True)
    t0 = time.time()
    oof_l14 = get_oof_lgbm(X_train, y_train, X_val, sanitized)
    print(f"    rmsle on val={rmsle(y_val_actual, oof_l14):.5f}  fit={time.time()-t0:.1f}s", flush=True)

    print("[L16] CatBoost-MW sentinel...", flush=True)
    t0 = time.time()
    oof_l16 = get_oof_catboost(X_train, y_train, X_val)
    print(f"    rmsle on val={rmsle(y_val_actual, oof_l16):.5f}  fit={time.time()-t0:.1f}s", flush=True)

    print("[L17] XGBoost-MW sentinel...", flush=True)
    t0 = time.time()
    oof_l17 = get_oof_xgboost(X_train, y_train, X_val, sanitized)
    print(f"    rmsle on val={rmsle(y_val_actual, oof_l17):.5f}  fit={time.time()-t0:.1f}s", flush=True)

    print("[L18] MLP-MW sentinel (single-seed, capped iters for speed)...", flush=True)
    t0 = time.time()
    oof_l18 = get_oof_mlp(X_train, y_train, X_val)
    print(f"    rmsle on val={rmsle(y_val_actual, oof_l18):.5f}  fit={time.time()-t0:.1f}s", flush=True)

    print(f"\n  Total OOF generation time: {time.time() - t_start:.1f}s", flush=True)

    # ---- Build meta training matrix ----
    banner("Stage 2 — train LGBM meta-learner on OOF predictions")

    X_meta = np.column_stack([oof_l14, oof_l16, oof_l17, oof_l18]).astype(np.float64)
    # Train meta on log1p(target) for consistency with how base models trained
    y_meta = np.log1p(y_val_actual.astype(np.float64))

    # 5-fold CV on the meta to find best_iter
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_best_iters = []
    fold_val_rmsles = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_meta)):
        dtr = lgb.Dataset(X_meta[tr_idx], label=y_meta[tr_idx],
                          feature_name=["L14", "L16", "L17", "L18"])
        dva = lgb.Dataset(X_meta[va_idx], label=y_meta[va_idx], reference=dtr,
                          feature_name=["L14", "L16", "L17", "L18"])
        m = lgb.train(META_PARAMS, dtr, num_boost_round=2000,
                      valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        fold_best_iters.append(m.best_iteration)
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_meta[va_idx]), 0.0)), 0.0)
        fold_val_rmsle = rmsle(y_val_actual[va_idx], pred_va)
        fold_val_rmsles.append(fold_val_rmsle)
        print(f"  fold {fold}: best_iter={m.best_iteration}, val_rmsle={fold_val_rmsle:.5f}", flush=True)

    avg_best_iter = int(np.mean(fold_best_iters) * 1.05)
    avg_val_rmsle = float(np.mean(fold_val_rmsles))
    print(f"\n  meta CV: avg val_rmsle={avg_val_rmsle:.5f}, avg best_iter={avg_best_iter}", flush=True)

    # baseline check: simple mean of OOF preds
    mean_oof = (oof_l14 + oof_l16 + oof_l17 + oof_l18) / 4.0
    mean_oof_rmsle = rmsle(y_val_actual, mean_oof)
    print(f"  simple mean OOF rmsle  : {mean_oof_rmsle:.5f}  (baseline)", flush=True)
    print(f"  meta improvement       : {mean_oof_rmsle - avg_val_rmsle:+.5f}", flush=True)

    # ---- Train final meta on all OOF data ----
    banner("Stage 3 — train final meta on full OOF data")
    dtr = lgb.Dataset(X_meta, label=y_meta, feature_name=["L14", "L16", "L17", "L18"])
    final_meta = lgb.train(META_PARAMS, dtr, num_boost_round=avg_best_iter)
    print(f"  final meta trained ({avg_best_iter} iterations)", flush=True)

    # show feature importances of meta — what does it think the right blend is?
    importances = dict(zip(["L14", "L16", "L17", "L18"], final_meta.feature_importance(importance_type="gain")))
    total_imp = sum(importances.values())
    print(f"  meta feature importance (gain):", flush=True)
    for k, v in importances.items():
        print(f"    {k}: {v / total_imp:.3f}", flush=True)

    # ---- Predict test ----
    banner("Stage 4 — predict test using full-trained base models + meta")

    SUB = ROOT / "artifacts" / "submissions"

    def load_test_pred(name):
        d = pd.read_csv(SUB / f"{name}__raw_local.csv")
        d["UniqueID"] = d["UniqueID"].astype(str)
        return d.set_index("UniqueID").loc[test_ids, "next_3m_txn_count"].to_numpy()

    # Use the existing FULL-trained predictions (L14/L16/L17/L18) for the test set
    test_l14 = load_test_pred("L14_lgbm_mw")
    test_l16 = load_test_pred("L16_catboost_mw")
    test_l17 = load_test_pred("L17_xgboost_mw")
    test_l18 = load_test_pred("L18_mlp_mw")

    X_test_meta = np.column_stack([test_l14, test_l16, test_l17, test_l18])
    test_meta_pred_log = np.maximum(final_meta.predict(X_test_meta), 0.0)
    test_meta_pred = np.maximum(np.expm1(test_meta_pred_log), 0.0)

    print(f"  meta test pred: min={test_meta_pred.min():.2f} "
          f"max={test_meta_pred.max():.2f} mean={test_meta_pred.mean():.2f} "
          f"median={np.median(test_meta_pred):.2f}", flush=True)

    # ---- Build final ensemble ----
    test_l7 = load_test_pred("L7_lgbm_v2")
    test_l8 = load_test_pred("L8_catboost")
    test_l10 = load_test_pred("L10_xgboost")
    v2_trio = (test_l7 + test_l8 + test_l10) / 3.0

    # E60 — replace E27's MW average with meta-learned MW blend
    e60 = 0.5 * v2_trio + 0.5 * test_meta_pred

    paths = make_submission(test_ids, e60, "E60_oof_stack")

    # Also save a "meta only" variant as L25 for ensemble diversity testing later
    paths_meta_only = make_submission(test_ids, test_meta_pred, "L25_meta_only_mw")

    summary = {
        "meta_cv_avg_val_rmsle": avg_val_rmsle,
        "simple_mean_oof_rmsle": mean_oof_rmsle,
        "meta_improvement_over_simple_mean": mean_oof_rmsle - avg_val_rmsle,
        "meta_feature_importance_gain": {k: float(v / total_imp) for k, v in importances.items()},
        "meta_avg_best_iter": avg_best_iter,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        "meta_only_submission": {k: str(v.relative_to(ROOT)) for k, v in paths_meta_only.items()},
    }
    with open(OUT_MODELS / "oof_stacking.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 17 summary")
    print(f"  meta CV val RMSLE    : {avg_val_rmsle:.5f}", flush=True)
    print(f"  simple-mean baseline : {mean_oof_rmsle:.5f}", flush=True)
    print(f"  meta improvement     : {mean_oof_rmsle - avg_val_rmsle:+.5f}", flush=True)
    print(f"  feature importance   : {importances}", flush=True)
    print(f"\n  E27 was LB 0.37832", flush=True)
    print(f"  Submission: {paths['log1p_zindi'].relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
