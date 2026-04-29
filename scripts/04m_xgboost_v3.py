"""Phase 4m — XGBoost on v2 features for ensemble diversity.

XGBoost uses level-wise tree growth (vs LGBM's leaf-wise, vs CatBoost's
oblivious). Three different growth strategies → meaningfully decorrelated
predictions across LGBM/CatBoost/XGBoost ensemble.

Pipeline mirrors L7/L8: tune best_iter, multi-seed bag refit on full train.

Outputs:
  artifacts/submissions/L13_xgboost_v3__raw_local.csv
  artifacts/submissions/L13_xgboost_v3__log1p_zindi.csv
  artifacts/models/xgboost.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
TRAIN_VAL_SPLIT = 0.80
MAX_ROUNDS = 8000
EARLY_STOPPING = 200
N_SEEDS = 5

PARAMS = {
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


def main() -> None:
    banner("Phase 4m — XGBoost on v2 features")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v3.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    print(f"  features: {len(feature_cols)}")

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]

    # Sanitize feature names just in case (XGBoost is generally tolerant but JSON exports break)
    sanitized = [slug(c) for c in feature_cols]

    # ---- Stage 1: best_iter via single split -----------------------------
    banner("Stage 1 — best_iter via 80/20 split")
    dtr = xgb.DMatrix(X_full[train_idx], label=y_full[train_idx], feature_names=sanitized)
    dva = xgb.DMatrix(X_full[val_idx], label=y_full[val_idx], feature_names=sanitized)
    sentinel = xgb.train(
        PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        evals=[(dva, "val")],
        early_stopping_rounds=EARLY_STOPPING,
        verbose_eval=False,
    )
    best_iter = sentinel.best_iteration
    pred_va_log = np.maximum(sentinel.predict(dva, iteration_range=(0, best_iter + 1)), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"  best_iter={best_iter}, val_rmsle={sentinel_val_rmsle:.5f}")
    print(f"  vs L7 sentinel (0.37637): {0.37637 - sentinel_val_rmsle:+.5f}")

    # ---- Stage 2: multi-seed bagging on full train -----------------------
    banner(f"Stage 2 — multi-seed bagging on FULL train ({N_SEEDS} seeds)")
    dfull = xgb.DMatrix(X_full, label=y_full, feature_names=sanitized)
    dtest = xgb.DMatrix(X_test, feature_names=sanitized)
    dval = xgb.DMatrix(X_full[val_idx], feature_names=sanitized)

    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        params = {**PARAMS, "seed": seed}
        m = xgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va_log = np.maximum(m.predict(dval), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_preds.append(pred_va)
        pred_te_log = np.maximum(m.predict(dtest), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed}  in-bag val rmsle={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L13_xgboost_v3")

    summary = {
        "params": PARAMS,
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val_rmsle),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "xgboost_v3.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4m summary")
    print(f"  best_iter            : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}")
    print(f"  averaged val RMSLE   : {val_rmsle_bag:.5f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
