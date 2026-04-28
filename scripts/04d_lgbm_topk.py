"""Phase 4d — LightGBM importance-ranked top-K feature selection.

Pragmatic version of "greedy feature selection for LightGBM":
  1. Fit a tuned LGBM on all 397 features. Compute averaged feature gain
     across 3 seeds.
  2. Sort features by gain (descending).
  3. Sweep top-K for K in a curated grid. For each K, refit LGBM with the
     same tuned hyperparameters and evaluate on the held-out 20% val.
  4. Pick best K by val RMSLE.
  5. Refit on full train data with best K + multi-seed averaging.
  6. Submit.

This is computationally tractable (~5 min) where strict greedy forward
through all 397 features would take hours.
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
MAX_ROUNDS = 6000
EARLY_STOPPING = 150
N_SEEDS_FINAL = 5
N_SEEDS_IMPORTANCE = 3
TOP_K_GRID = [20, 30, 50, 75, 100, 150, 200, 300, 397]

# Use the best config from 04c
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
    banner("Phase 4d — LightGBM importance-ranked top-K feature selection")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    sanitized = [slug(c) for c in feature_cols]
    name_map = dict(zip(sanitized, feature_cols))

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]
    X_tr, X_va = X_full[train_idx], X_full[val_idx]
    y_tr, y_va = y_full[train_idx], y_full[val_idx]
    actual_va = real_train.iloc[val_idx]["next_3m_txn_count"].to_numpy()

    # =====================================================================
    # Stage 1: importance ranking via 3-seed average
    # =====================================================================
    banner("Stage 1 — feature importance via 3-seed averaging")
    importances = np.zeros(len(feature_cols))
    for seed in range(N_SEEDS_IMPORTANCE):
        params = {**TUNED_PARAMS, "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed}
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=sanitized)
        model = lgb.train(
            params, dtr,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        gains = model.feature_importance(importance_type="gain")
        order_in_model = model.feature_name()
        # map back to original feature_cols order
        for name_san, gain in zip(order_in_model, gains):
            i = sanitized.index(name_san)
            importances[i] += gain
    importances /= N_SEEDS_IMPORTANCE

    # sorted by gain descending
    importance_order = np.argsort(-importances)
    print(f"  importance computed across {N_SEEDS_IMPORTANCE} seeds")
    print(f"  features with zero gain: {(importances == 0).sum()}")
    print(f"  top 30 by averaged gain:")
    for rank, i in enumerate(importance_order[:30], 1):
        print(f"    {rank:3d}. {feature_cols[i]:45s}  gain={importances[i]:.1f}")

    # =====================================================================
    # Stage 2: top-K sweep
    # =====================================================================
    banner(f"Stage 2 — top-K sweep over K in {TOP_K_GRID}")
    sweep_results = []
    for k in TOP_K_GRID:
        if k > len(feature_cols):
            continue
        idx_k = importance_order[:k]
        sub_sanitized = [sanitized[i] for i in idx_k]
        X_tr_k = X_tr[:, idx_k]
        X_va_k = X_va[:, idx_k]
        dtr = lgb.Dataset(X_tr_k, label=y_tr, feature_name=sub_sanitized)
        dva = lgb.Dataset(X_va_k, label=y_va, reference=dtr, feature_name=sub_sanitized)
        model = lgb.train(
            TUNED_PARAMS, dtr,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_iter = model.best_iteration
        pred_va_log = np.maximum(model.predict(X_va_k, num_iteration=best_iter), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_rmsle = rmsle(actual_va, pred_va)
        sweep_results.append({"k": k, "best_iter": int(best_iter), "val_rmsle": float(val_rmsle)})
        print(f"  k={k:4d}  best_iter={best_iter:5d}  val_rmsle={val_rmsle:.5f}")

    sweep_results.sort(key=lambda x: x["val_rmsle"])
    best = sweep_results[0]
    print(f"\n  best K: {best['k']} → val_rmsle {best['val_rmsle']:.5f}, best_iter {best['best_iter']}")

    # =====================================================================
    # Stage 3: multi-seed bagging on best K
    # =====================================================================
    banner(f"Stage 3 — multi-seed bagging on K={best['k']} ({N_SEEDS_FINAL} seeds)")
    idx_best = importance_order[: best["k"]]
    X_full_k = X_full[:, idx_best]
    X_test_k = X_test[:, idx_best]
    sub_sanitized = [sanitized[i] for i in idx_best]

    test_preds = []
    val_preds = []
    seed_results = []
    for seed in range(N_SEEDS_FINAL):
        params = {**TUNED_PARAMS, "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_full_k, label=y_full, feature_name=sub_sanitized)
        model = lgb.train(params, dfull, num_boost_round=int(best["best_iter"] * 1.05))

        # in-bag val (val is in train since we refit on full)
        pred_va_log = np.maximum(model.predict(X_va[:, idx_best]), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_preds.append(pred_va)

        pred_te_log = np.maximum(model.predict(X_test_k), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)

        seed_results.append({"seed": seed})
        print(f"  seed={seed}  in-bag val rmsle={rmsle(actual_va, pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    print(f"\n  averaged test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")
    print(f"  averaged in-bag val rmsle: {rmsle(actual_va, val_pred_avg):.5f}")

    # write submission
    paths = make_submission(test_ids, test_pred_avg, "L4_lgbm_topk")

    # also write the top-K feature list
    feature_subset = {
        "k": best["k"],
        "features_in_order": [feature_cols[i] for i in idx_best],
        "feature_gains": [float(importances[i]) for i in idx_best],
    }
    with open(OUT_MODELS / "lgbm_topk_features.json", "w") as f:
        json.dump(feature_subset, f, indent=2)

    summary = {
        "params": TUNED_PARAMS,
        "stage1_importance_seeds": N_SEEDS_IMPORTANCE,
        "stage2_topk_sweep": sweep_results,
        "stage2_best_k": best["k"],
        "stage2_best_val_rmsle": best["val_rmsle"],
        "stage3_n_seeds": N_SEEDS_FINAL,
        "stage3_seed_results": seed_results,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_topk_final.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4d summary")
    print(f"  best K                : {best['k']} features (of {len(feature_cols)})")
    print(f"  Stage 2 val RMSLE     : {best['val_rmsle']:.5f}")
    print(f"  vs Stage 0 (all)      : {sweep_results[-1]['val_rmsle'] - best['val_rmsle']:+.5f}")
    print(f"  Multi-seed averaging  : {N_SEEDS_FINAL} seeds")
    print(f"  Projected public LB   : ~{best['val_rmsle'] + 0.009:.4f}")
    print(f"  Top 25 cutoff         : 0.379")
    print(f"  Gap to top 25         : {(best['val_rmsle'] + 0.009) - 0.379:+.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
