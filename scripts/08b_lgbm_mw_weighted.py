"""Phase 8b — Sample-weighted multi-window LGBM (L15).

L14 ran the L7 recipe on the full 4-window stack and landed LB 0.3880 — slightly
worse than L7's 0.3875. Likely cause: target distribution shift. Nov-Jan target
mean = 145; the other 3 quarters are 141-145. Only 20% of the 42k stacked rows
come from Nov-Jan, so the model is pulled toward the off-target mixture mean
and slightly underestimates Nov-Jan (test pred mean 138.85 vs 2015_10 train
target mean 145.05 — ~4% underestimate).

L15 fix: upweight the 2015_10 rows so the loss focuses on the Nov-Jan
distribution while still benefiting from the augmentation. Weight schedule:
  - 2015_10 rows: weight = 4.0  (matches the row imbalance ratio ~34k/8.4k ≈ 4)
  - 2015_07 rows: weight = 1.5  (closest seasonally to Nov-Jan target window)
  - 2015_04 rows: weight = 1.0
  - 2015_01 rows: weight = 1.0

Effective sample size when weights are 4/1.5/1/1: 4*8355 + 1.5*11667 + 1*11416
+ 1*11221 = ~73k. Nov-Jan rows now make ~46% of the effective loss vs ~20%
in unweighted — a real shift toward the LB distribution.

Otherwise identical to L14 (same params, same 7-seed bag).

Outputs:
    artifacts/submissions/L15_lgbm_mw_w__raw_local.csv
    artifacts/submissions/L15_lgbm_mw_w__log1p_zindi.csv
    artifacts/models/lgbm_multiwindow_weighted.json
    artifacts/models/lgbm_mw_w_test_preds.csv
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
N_SEEDS_FINAL = 7

WEIGHTS = {
    "2015_01": 1.0,
    "2015_04": 1.0,
    "2015_07": 1.5,
    "2015_10": 4.0,
}

TUNED_PARAMS = {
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


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 8b — Sample-weighted multi-window LGBM (L15)")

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
    print(f"  weight schedule    : {WEIGHTS}")

    weights = train_stack["window_label"].map(WEIGHTS).to_numpy(dtype=np.float64)
    print(f"  effective sample size: {weights.sum():.0f}  "
          f"(vs raw {len(train_stack)})")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    # ---- Stage 1: sentinel — train on early 3 cutoffs (weighted), val on 2015_10 -
    banner("Stage 1 — sentinel: train on 01/04/07 (weighted), val on 2015_10")
    print(f"  train rows : {len(train_idx)}  val rows : {len(val_idx)}")

    # for sentinel, only use the 3 early-window weights (no 2015_10 in train)
    w_train = weights[train_idx]

    dtr = lgb.Dataset(
        X_full[train_idx], label=y_full[train_idx],
        weight=w_train, feature_name=sanitized,
    )
    dva = lgb.Dataset(
        X_full[val_idx], label=y_full[val_idx],
        reference=dtr, feature_name=sanitized,
    )
    sentinel = lgb.train(
        TUNED_PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False),
                   lgb.log_evaluation(500)],
    )
    best_iter = sentinel.best_iteration
    pred_va_log = np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"\n  sentinel: best_iter={best_iter}, val_rmsle (2015_10)={sentinel_val_rmsle:.5f}")
    print(f"  L14 sentinel was 0.38460 (unweighted) — change "
          f"{sentinel_val_rmsle - 0.38460:+.5f}")

    # ---- Stage 2: multi-seed bag on FULL stacked train (weighted) ---------
    banner(f"Stage 2 — multi-seed bag on full stack ({N_SEEDS_FINAL} seeds, "
           f"best_iter={int(best_iter * 1.05)})")
    test_preds = []
    val_preds_for_eval = []
    for seed in range(N_SEEDS_FINAL):
        params = {
            **TUNED_PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(
            X_full, label=y_full,
            weight=weights, feature_name=sanitized,
        )
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))

        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds_for_eval.append(pred_va)

        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed}  in-bag val rmsle (2015_10)="
              f"{rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds_for_eval, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle (2015_10): {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")
    print(f"  L14 test pred mean was 138.85; 2015_10 train target mean is 145.05")
    print(f"  → if mean shifted toward 145, weight schedule is doing its job")

    paths = make_submission(test_ids, test_pred_avg, "L15_lgbm_mw_w")

    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "lgbm_mw_w_test_preds.csv", index=False
    )

    summary = {
        "params": TUNED_PARAMS,
        "weights": WEIGHTS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle_2015_10": float(sentinel_val_rmsle),
        "averaged_in_bag_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS_FINAL,
        "stacked_train_rows": int(len(train_stack)),
        "effective_sample_size": float(weights.sum()),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_multiwindow_weighted.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 8b summary")
    print(f"  features used        : {len(feature_cols)}")
    print(f"  best_iter (sentinel) : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}  (vs L14: 0.38460)")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L7  was              : 0.376 sentinel, 0.3875 LB")
    print(f"  L14 was              : 0.385 sentinel, 0.3880 LB")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
