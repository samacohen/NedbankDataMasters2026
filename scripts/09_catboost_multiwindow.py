"""Phase 9 — CatBoost on multi-window stacked features (L16).

L14 (LGBM-MW) was decorrelated from L7 (LGBM-v2) at Pearson 0.983 — that
decorrelation drove E11's win (LB 0.3812 vs E4's 0.3833).

Hypothesis: CatBoost-MW will be similarly decorrelated from CatBoost-v2 (L8).
Adding it gives the ensemble another decorrelated dimension.

Mirrors L14's structure with CatBoost params from L8 (oblivious trees,
Bernoulli bootstrap). Sentinel: train on early 3 cutoffs, val on 2015_10
real labels (LB-like). Final: 5-seed bag on full 4-window stack.

Outputs:
    artifacts/submissions/L16_catboost_mw__raw_local.csv
    artifacts/submissions/L16_catboost_mw__log1p_zindi.csv
    artifacts/models/catboost_multiwindow.json
    artifacts/models/catboost_mw_test_preds.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
MAX_ITER = 8000
EARLY_STOPPING = 250
N_SEEDS = 5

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


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 9 — CatBoost on multi-window stack (L16)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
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

    sentinel = CatBoostRegressor(iterations=MAX_ITER, **CB_PARAMS)
    sentinel.fit(
        X_full[train_idx], y_full[train_idx],
        eval_set=(X_full[val_idx], y_full[val_idx]),
        early_stopping_rounds=EARLY_STOPPING,
        verbose=500,
    )
    best_iter = sentinel.get_best_iteration()
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_full[val_idx]), 0.0)), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"\n  sentinel: best_iter={best_iter}, val_rmsle (2015_10)={sentinel_val_rmsle:.5f}")
    print(f"  L14 (LGBM-MW) sentinel was 0.38460 — change "
          f"{sentinel_val_rmsle - 0.38460:+.5f}")

    # ---- Stage 2: multi-seed bag on FULL stacked train -------------------
    banner(f"Stage 2 — multi-seed bag on full stack ({N_SEEDS} seeds, "
           f"best_iter={int(best_iter * 1.05)})")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        params = {**CB_PARAMS, "random_seed": seed}
        m = CatBoostRegressor(iterations=int(best_iter * 1.05), **params)
        m.fit(X_full, y_full, verbose=False)

        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds.append(pred_va)

        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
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

    paths = make_submission(test_ids, test_pred_avg, "L16_catboost_mw")

    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "catboost_mw_test_preds.csv", index=False
    )

    summary = {
        "params": CB_PARAMS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle_2015_10": float(sentinel_val_rmsle),
        "averaged_in_bag_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS,
        "stacked_train_rows": int(len(train_stack)),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "catboost_multiwindow.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 9 summary")
    print(f"  features used        : {len(feature_cols)}")
    print(f"  best_iter (sentinel) : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L14 (LGBM-MW)        : 0.385 sentinel, 0.3880 LB")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
