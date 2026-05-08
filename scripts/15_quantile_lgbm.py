"""Phase 15 — Quantile LGBM at q=0.5 on multi-window stack (L22).

Same architecture as L14 (LGBM-MW) but with quantile loss instead of MSE.
Quantile-0.5 is median regression. Different conditional estimator → different
mistakes than L2-on-log. Should produce decorrelated predictions even on the
same data (loss function changes the optimum).

Outputs:
    artifacts/submissions/L22_quantile_lgbm__*.csv
    artifacts/models/quantile_lgbm.json
    artifacts/models/quantile_lgbm_test_preds.csv
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
MAX_ROUNDS = 12000
EARLY_STOPPING = 250
N_SEEDS = 5

PARAMS = {
    "objective": "quantile",
    "alpha": 0.5,                  # median regression
    "metric": "quantile",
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
}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 15 — Quantile LGBM (q=0.5) on MW stack (L22)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    sanitized = [slug(c) for c in feature_cols]
    print(f"  rows: {len(train_stack)}, features: {len(feature_cols)}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    # Stage 1: sentinel
    banner("Stage 1 — sentinel: train on 01/04/07, val on 2015_10")
    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(
        X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized
    )
    params = {**PARAMS, "seed": SEED}
    sentinel = lgb.train(
        params, dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False),
                   lgb.log_evaluation(500)],
    )
    best_iter = sentinel.best_iteration
    pred_va_log = np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val = rmsle(actual_full[val_idx], pred_va)
    print(f"  sentinel: best_iter={best_iter}, val_rmsle={sentinel_val:.5f}")
    print(f"  L14 (L2 LGBM-MW) was 0.38460 — change {sentinel_val - 0.38460:+.5f}")

    # Stage 2: multi-seed bag on full data
    banner(f"Stage 2 — {N_SEEDS}-seed bag on full stack (best_iter={int(best_iter * 1.05)})")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        sp = {
            **PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        m = lgb.train(sp, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds.append(pred_va)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed} in-bag val={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L22_quantile_lgbm")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "quantile_lgbm_test_preds.csv", index=False
    )

    summary = {
        "params": PARAMS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "quantile_lgbm.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 15 summary")
    print(f"  sentinel val RMSLE   : {sentinel_val:.5f}")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  Submission: {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
