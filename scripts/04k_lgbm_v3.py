"""Phase 4k — L3-style LightGBM on the v2 (enriched) feature matrix.

Lessons from L4/L5 underperforming L3:
  - More training data beats better val signal (no fold holdout for final fit)
  - More features beat fewer (no top-K pruning)
  - Multi-seed bagging on FULL train > fold-averaging on subsets

This script reproduces L3's recipe but uses the v2 enriched feature matrix
(adds TransactionBatchDescription, per-week recency, reversal stats, active
day counts — 66 new features on top of the original 397 = 463 total).

Pipeline:
  1. Tune `best_iter` on a single 80/20 customer-level split (sanity only).
  2. Refit on ALL 8,360 train customers across N seeds, with best_iter * 1.05.
  3. Average test predictions across seeds.
  4. Submit.

Outputs:
  artifacts/submissions/L11_lgbm_v3__raw_local.csv
  artifacts/submissions/L11_lgbm_v3__log1p_zindi.csv
  artifacts/models/lgbm_v2.json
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

SEED = 42
TRAIN_VAL_SPLIT = 0.80
MAX_ROUNDS = 8000
EARLY_STOPPING = 200
N_SEEDS_FINAL = 7  # bumped up from 5 for more variance reduction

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
    banner("Phase 4k — LightGBM on v2 (enriched) features, L3-style training")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v3.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    sanitized = [slug(c) for c in feature_cols]
    print(f"  features: {len(feature_cols)}")

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    # ---- Stage 1: find best_iter via a single 80/20 split -----------------
    banner("Stage 1 — find best_iter via 80/20 split (single sanity)")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]

    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        TUNED_PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    best_iter = sentinel.best_iteration
    pred_va_log = np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"  sanity: best_iter={best_iter}, val_rmsle={sentinel_val_rmsle:.5f}")
    print(f"  vs L3 baseline val (0.38893) — improvement {0.38893 - sentinel_val_rmsle:+.5f}")

    # ---- Stage 2: multi-seed bagging refit on FULL train ------------------
    banner(f"Stage 2 — multi-seed bagging on FULL train ({N_SEEDS_FINAL} seeds, best_iter={int(best_iter * 1.05)})")
    test_preds = []
    val_preds_for_eval = []
    for seed in range(N_SEEDS_FINAL):
        params = {
            **TUNED_PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        model = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))

        # in-bag val for sanity
        pred_va = np.maximum(np.expm1(np.maximum(model.predict(X_full[val_idx]), 0.0)), 0.0)
        val_preds_for_eval.append(pred_va)

        pred_te = np.maximum(np.expm1(np.maximum(model.predict(X_test), 0.0)), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed}  in-bag val rmsle={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds_for_eval, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")
    print(f"  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")

    paths = make_submission(test_ids, test_pred_avg, "L11_lgbm_v3")

    summary = {
        "params": TUNED_PARAMS,
        "best_iter_sentinel": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val_rmsle),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS_FINAL,
        "averaged_in_bag_val_rmsle": float(val_rmsle_bag),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_v3.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4k summary")
    print(f"  features used        : {len(feature_cols)} (66 new vs L3's 397)")
    print(f"  best_iter (sentinel) : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}")
    print(f"  averaged val RMSLE   : {val_rmsle_bag:.5f}")
    print(f"  L3 was               : 0.38893 sentinel, 0.398 LB")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
