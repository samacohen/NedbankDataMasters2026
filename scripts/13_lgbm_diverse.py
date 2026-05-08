"""Phase 13 — Hyperparameter-diverse LGBM bag (L20).

L14/L16/L17 are 0.99+ correlated with each other internally because they all
use similar hyperparameters (num_leaves=31, lr=0.015-0.03, depth=6-unlimited)
on the same multi-window stack. Adding more seeds of those configs hits
diminishing returns immediately.

For genuine intra-LGBM decorrelation we need *different* hyperparameter
configurations, not seed-only siblings. Each config below produces a
fundamentally different decision surface:

  Config A — deep + fast        : captures high-order interactions
  Config B — shallow + slow      : smooth, heavily regularized fits
  Config C — DART (tree dropout) : different optimization landscape entirely

L14 sits in the middle of this spectrum; A and B span the extremes.

For each config:
  1. Sentinel run: train on early 3 cutoffs, val on 2015_10 (LB-like).
  2. Multi-seed bag (5 seeds) on full 4-window stack.
  3. Save individual test preds for ensemble correlation analysis.

Outputs
-------
    artifacts/submissions/L20A_lgbm_deep__*.csv
    artifacts/submissions/L20B_lgbm_shallow__*.csv
    artifacts/submissions/L20C_lgbm_dart__*.csv
    artifacts/submissions/L20_avg_diverse__*.csv  (avg of A, B, C)
    artifacts/models/lgbm_diverse.json
    artifacts/models/lgbm_diverse_*_test_preds.csv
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
EARLY_STOPPING = 200
N_SEEDS = 5

CONFIGS = {
    "A_deep_fast": {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": 10,
        "min_child_samples": 10,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.70,
        "bagging_freq": 5,
        "lambda_l1": 0.5,
        "lambda_l2": 0.5,
        "verbose": -1,
    },
    "B_shallow_slow": {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.005,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 100,
        "feature_fraction": 0.95,
        "bagging_fraction": 0.95,
        "bagging_freq": 5,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "verbose": -1,
    },
    "C_dart": {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "dart",
        "learning_rate": 0.02,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 30,
        "feature_fraction": 0.90,
        "bagging_fraction": 0.90,
        "bagging_freq": 5,
        "drop_rate": 0.10,
        "skip_drop": 0.50,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
    },
}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def train_one_config(
    config_name: str,
    base_params: dict,
    X_full: np.ndarray,
    y_full: np.ndarray,
    actual_full: np.ndarray,
    X_test: np.ndarray,
    sanitized: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, dict]:
    banner(f"Training config {config_name}")
    print(f"  params: {base_params}")

    is_dart = base_params.get("boosting_type") == "dart"

    # Stage 1: sentinel
    print(f"\n  [stage 1] sentinel — train on early 3 cutoffs, val on 2015_10")
    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(
        X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized
    )
    params = {**base_params, "seed": SEED}

    callbacks = [lgb.log_evaluation(500)]
    if not is_dart:
        # DART doesn't support early stopping cleanly
        callbacks.insert(0, lgb.early_stopping(EARLY_STOPPING, verbose=False))

    sentinel = lgb.train(
        params, dtr,
        num_boost_round=MAX_ROUNDS if not is_dart else 2000,  # cap DART
        valid_sets=[dva], valid_names=["val"],
        callbacks=callbacks,
    )
    if is_dart:
        # DART doesn't track best_iteration, use full
        best_iter = sentinel.current_iteration()
    else:
        best_iter = sentinel.best_iteration

    pred_va_log = np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val = rmsle(actual_full[val_idx], pred_va)
    print(f"  sentinel: best_iter={best_iter}, val_rmsle (2015_10)={sentinel_val:.5f}")

    # Stage 2: multi-seed bag on full data
    print(f"\n  [stage 2] {N_SEEDS}-seed bag on full stack, "
          f"best_iter={int(best_iter * 1.05)}")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        sp = {
            **base_params,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        if is_dart:
            sp["drop_seed"] = seed
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        m = lgb.train(sp, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds.append(pred_va)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"    seed={seed} in-bag val={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  averaged in-bag val rmsle (2015_10): {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f}")

    info = {
        "config_name": config_name,
        "params": base_params,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_seeds": N_SEEDS,
    }
    return test_pred_avg, info


def main() -> None:
    banner("Phase 13 — Hyperparameter-diverse LGBM bag (L20)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    sanitized = [slug(c) for c in feature_cols]
    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]

    print(f"  stacked train rows : {len(train_stack)}")
    print(f"  features           : {len(feature_cols)}")
    print(f"  configs to train   : {list(CONFIGS.keys())}")

    all_preds = {}
    all_info = {}
    for cname, params in CONFIGS.items():
        test_pred, info = train_one_config(
            cname, params, X_full, y_full, actual_full,
            X_test, sanitized, train_idx, val_idx
        )
        all_preds[cname] = test_pred
        all_info[cname] = info

        # save individual submission
        sub_name = f"L20{cname[0]}_lgbm_{cname.split('_', 1)[1]}"
        paths = make_submission(test_ids, test_pred, sub_name)
        info["submission_files"] = {
            k: str(v.relative_to(ROOT)) for k, v in paths.items()
        }
        pd.DataFrame({"UniqueID": test_ids, "pred": test_pred}).to_csv(
            OUT_MODELS / f"lgbm_diverse_{cname}_test_preds.csv", index=False
        )

    # ---- average of A, B, C ----
    banner("Combining: avg(A, B, C)")
    bag_avg = np.mean(list(all_preds.values()), axis=0)
    avg_paths = make_submission(test_ids, bag_avg, "L20_avg_diverse")
    print(f"  bag avg: min={bag_avg.min():.2f} max={bag_avg.max():.2f} "
          f"mean={bag_avg.mean():.2f} median={np.median(bag_avg):.2f}")

    # ---- summary ----
    summary = {
        "configs": all_info,
        "bag_avg_submission": {
            k: str(v.relative_to(ROOT)) for k, v in avg_paths.items()
        },
    }
    with open(OUT_MODELS / "lgbm_diverse.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 13 summary")
    print(f"  reference: L14 (LGBM-MW baseline) sentinel was 0.38460")
    print()
    for cname, info in all_info.items():
        print(f"  {cname:18s} sentinel={info['sentinel_val_rmsle']:.5f} "
              f"(vs L14: {info['sentinel_val_rmsle'] - 0.38460:+.5f})")
    print()
    print(f"  Next: check correlations w/ L14/L16/L17/E27.")
    print(f"  Run: python -c 'import pandas as pd; ...' (see ensemble v8 script)")


if __name__ == "__main__":
    main()
