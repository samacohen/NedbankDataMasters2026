"""Phase 10 — XGBoost on multi-window stacked features (L17).

Mirrors L14 (LGBM-MW) and L16 (CatBoost-MW). Same multi-window stack, same
sentinel/bag pattern, but with XGBoost's level-wise tree growth.

Goal: third decorrelated multi-window model so the ensemble has 6 models
spanning {L7,L8,L10} (v2 trio, leaf-wise/oblivious/level-wise on 8k rows)
× {L14,L16,L17} (multi-window trio, same growth strategies on 42k rows).

Outputs:
    artifacts/submissions/L17_xgboost_mw__raw_local.csv
    artifacts/submissions/L17_xgboost_mw__log1p_zindi.csv
    artifacts/models/xgboost_multiwindow.json
    artifacts/models/xgboost_mw_test_preds.csv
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
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
MAX_ROUNDS = 12000
EARLY_STOPPING = 250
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
    banner("Phase 10 — XGBoost on multi-window stack (L17)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    sanitized = [slug(c) for c in feature_cols]
    print(f"  stacked train rows : {len(train_stack)}")
    print(f"  test rows          : {len(test_feats)}")
    print(f"  features           : {len(feature_cols)}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    # ---- Stage 1: sentinel — train on 01/04/07, val on 2015_10 -----------
    banner("Stage 1 — sentinel: train on 01/04/07, val on 2015_10")
    print(f"  train rows : {len(train_idx)}  val rows : {len(val_idx)}")

    dtr = xgb.DMatrix(X_full[train_idx], label=y_full[train_idx], feature_names=sanitized)
    dva = xgb.DMatrix(X_full[val_idx], label=y_full[val_idx], feature_names=sanitized)
    sentinel = xgb.train(
        PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        evals=[(dva, "val")],
        early_stopping_rounds=EARLY_STOPPING,
        verbose_eval=500,
    )
    best_iter = sentinel.best_iteration
    pred_va_log = np.maximum(sentinel.predict(dva, iteration_range=(0, best_iter + 1)), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"\n  sentinel: best_iter={best_iter}, val_rmsle (2015_10)={sentinel_val_rmsle:.5f}")
    print(f"  L14 (LGBM-MW) sentinel was 0.38460 — change "
          f"{sentinel_val_rmsle - 0.38460:+.5f}")

    # ---- Stage 2: multi-seed bag on FULL stacked train -------------------
    banner(f"Stage 2 — multi-seed bag on full stack ({N_SEEDS} seeds, "
           f"best_iter={int(best_iter * 1.05)})")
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
        print(f"  seed={seed}  in-bag val rmsle (2015_10)="
              f"{rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle (2015_10): {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L17_xgboost_mw")

    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "xgboost_mw_test_preds.csv", index=False
    )

    summary = {
        "params": PARAMS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle_2015_10": float(sentinel_val_rmsle),
        "averaged_in_bag_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS,
        "stacked_train_rows": int(len(train_stack)),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "xgboost_multiwindow.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 10 summary")
    print(f"  features used        : {len(feature_cols)}")
    print(f"  best_iter (sentinel) : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L14 (LGBM-MW)        : 0.385 sentinel, 0.3880 LB")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
