"""Phase 8 — LightGBM on multi-window stacked features.

Uses the L7 recipe (slow_lr_smaller, 7-seed bag, full-data fit) but on the
~42k-row stacked dataset from 4 historical 3-month prediction windows.

Validation strategy
-------------------
Sentinel: train on 2015_01/04/07 cutoffs, validate on 2015_10 cutoff using
the real Train.csv labels. This mimics the LB distribution exactly (predict
Nov-Jan from Oct cutoff features). Val RMSLE here is the most LB-like signal
we have.

Final fit
---------
Multi-seed bag on ALL 4 cutoffs (full stacked train, ~42k rows). Predict
test set (3,584 customers @ cutoff 2015-10-31).

Outputs
-------
    artifacts/submissions/L14_lgbm_mw__raw_local.csv
    artifacts/submissions/L14_lgbm_mw__log1p_zindi.csv
    artifacts/models/lgbm_multiwindow.json
    artifacts/models/lgbm_mw_test_preds.csv      (for ensembling)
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
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_ROUNDS = 12000
EARLY_STOPPING = 250
N_SEEDS_FINAL = 7

# Same recipe as L7 (LB 0.3875)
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
    banner("Phase 8 — LightGBM on multi-window stack")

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
    print(f"  window distribution:")
    for label, n in train_stack["window_label"].value_counts().sort_index().items():
        print(f"    {label}: {n}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    # ---- Stage 1: sentinel — train on early 3 cutoffs, val on 2015_10 -----
    banner("Stage 1 — sentinel: train on 01/04/07, val on 2015_10 (LB-like)")

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    print(f"  train rows : {len(train_idx)}  (windows 2015_01/04/07)")
    print(f"  val rows   : {len(val_idx)}  (window 2015_10, real labels)")

    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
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
    print(f"  L7 sentinel was 0.376 — improvement {0.376 - sentinel_val_rmsle:+.5f}")
    print(f"  L7 LB was 0.3875; gap from sentinel→LB ≈ +0.011")

    # also report test prediction from the sentinel as a sanity check
    pred_te_sentinel = np.maximum(np.expm1(np.maximum(sentinel.predict(X_test, num_iteration=best_iter), 0.0)), 0.0)
    print(f"  sentinel test pred: min={pred_te_sentinel.min():.2f} "
          f"max={pred_te_sentinel.max():.2f} mean={pred_te_sentinel.mean():.2f} "
          f"median={np.median(pred_te_sentinel):.2f}")

    # ---- Stage 2: multi-seed bagging on FULL stacked train ----------------
    banner(f"Stage 2 — multi-seed bag on full stack ({N_SEEDS_FINAL} seeds, "
           f"best_iter={int(best_iter * 1.05)})")
    test_preds = []
    val_preds_for_eval = []  # in-bag val on the 2015_10 rows for sanity
    for seed in range(N_SEEDS_FINAL):
        params = {
            **TUNED_PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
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

    # ---- Submit -----------------------------------------------------------
    paths = make_submission(test_ids, test_pred_avg, "L14_lgbm_mw")

    # save test preds csv for ensembling
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "lgbm_mw_test_preds.csv", index=False
    )

    summary = {
        "params": TUNED_PARAMS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle_2015_10": float(sentinel_val_rmsle),
        "averaged_in_bag_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS_FINAL,
        "stacked_train_rows": int(len(train_stack)),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_multiwindow.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 8 summary")
    print(f"  features used        : {len(feature_cols)} (v2 + cutoff_month/year)")
    print(f"  best_iter (sentinel) : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}  (LB-like, on 2015_10)")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L7 was               : 0.376 sentinel, 0.3875 LB")
    print(f"  E4 best ensemble was : 0.3833 LB (current best)")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
