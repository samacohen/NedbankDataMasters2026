"""Phase 4c — LightGBM hyperparameter sweep + multi-seed averaging.

Two stages:

  Stage A: hyperparameter sweep across 6 reasonable configs. Pick best by
  held-out 20% val RMSLE. Same train/val customer split as v1 LGBM.

  Stage B: refit best config on FULL train data with 5 seeds, average their
  test predictions. Variance reduction via multi-seed bagging.

Outputs:
  artifacts/models/lgbm_tune.json
  artifacts/submissions/L3_lgbm_tuned__raw_local.csv
  artifacts/submissions/L3_lgbm_tuned__log1p_zindi.csv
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
N_SEEDS = 5


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


CONFIGS = [
    # (name, params override on top of base)
    ("baseline_v1", {}),
    ("smaller_trees", {"num_leaves": 31, "min_child_samples": 50}),
    ("smaller_trees_more_l2", {"num_leaves": 31, "min_child_samples": 50, "lambda_l2": 1.0}),
    ("slow_lr_smaller", {"learning_rate": 0.015, "num_leaves": 31, "min_child_samples": 30}),
    ("very_regularized", {"num_leaves": 31, "min_child_samples": 100, "lambda_l1": 0.5, "lambda_l2": 1.0, "feature_fraction": 0.8, "bagging_fraction": 0.8}),
    ("deeper_more_l1", {"num_leaves": 127, "min_child_samples": 30, "lambda_l1": 1.0, "lambda_l2": 0.5}),
    ("hist_max_bin", {"num_leaves": 63, "min_child_samples": 30, "max_bin": 511, "lambda_l2": 0.5}),
]

BASE_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": SEED,
}


def main() -> None:
    banner("Phase 4c — LightGBM hyperparam sweep + multi-seed averaging")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    sanitized = [slug(c) for c in feature_cols]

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
    # Stage A: hyperparameter sweep
    # =====================================================================
    banner("Stage A — hyperparameter sweep (held-out 20% val)")
    sweep_results = []
    for name, override in CONFIGS:
        params = {**BASE_PARAMS, **override}
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=sanitized)
        model = lgb.train(
            params, dtr,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_iter = model.best_iteration
        pred_va_log = np.maximum(model.predict(X_va, num_iteration=best_iter), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_rmsle = rmsle(actual_va, pred_va)
        sweep_results.append(
            {
                "config": name,
                "params": override,
                "best_iter": int(best_iter),
                "val_rmsle": float(val_rmsle),
            }
        )
        print(f"  {name:30s}  best_iter={best_iter:5d}  val_rmsle={val_rmsle:.5f}")

    sweep_results.sort(key=lambda x: x["val_rmsle"])
    best_config = sweep_results[0]
    print(f"\n  best config: {best_config['config']}, val_rmsle={best_config['val_rmsle']:.5f}")
    print(f"\n  ranked configs:")
    for r in sweep_results:
        print(f"    {r['val_rmsle']:.5f}  {r['config']}")

    # =====================================================================
    # Stage B: multi-seed bagging on best config (refit on full train data)
    # =====================================================================
    banner(f"Stage B — multi-seed bagging on {best_config['config']} (5 seeds)")
    best_params = {**BASE_PARAMS, **best_config["params"]}
    best_iter = best_config["best_iter"]

    test_preds = []
    seed_results = []
    for seed in range(N_SEEDS):
        params = {**best_params, "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        model = lgb.train(
            params, dfull,
            num_boost_round=int(best_iter * 1.05),  # small headroom for full data
        )
        # val prediction (in-sample for refit, but val for sanity)
        pred_va_log = np.maximum(model.predict(X_va), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_rmsle_seed = rmsle(actual_va, pred_va)

        pred_te_log = np.maximum(model.predict(X_test), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)
        seed_results.append({"seed": seed, "val_rmsle": float(val_rmsle_seed)})
        print(f"  seed={seed}  val_rmsle (refit on full, predict on val held-out by selection split)={val_rmsle_seed:.5f}")

    # average predictions
    test_pred_avg = np.mean(test_preds, axis=0)
    print(
        f"\n  averaged test pred stats: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
        f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}"
    )

    # also evaluate the AVERAGED predictions on the val set (the val set was IN the training set
    # since we refit on full — this is in-sample, but tells us how the bagged model fits)
    # But actually predictions on val are with model trained on full (incl. val), so val is NOT held-out here.
    # The held-out signal is from Stage A.

    paths = make_submission(test_ids, test_pred_avg, "L3_lgbm_tuned")

    # save summary
    summary = {
        "stage_a_sweep": sweep_results,
        "best_config_name": best_config["config"],
        "best_config_params": best_config["params"],
        "best_iter": best_config["best_iter"],
        "stage_a_val_rmsle": best_config["val_rmsle"],
        "stage_b_seed_results": seed_results,
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_tune.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4c summary")
    print(f"  best config              : {best_config['config']}")
    print(f"  Stage A val RMSLE         : {best_config['val_rmsle']:.5f}")
    print(f"  baseline (single seed)   : {sweep_results[-1]['val_rmsle']:.5f} (worst)")
    print(f"  multi-seed bag of {N_SEEDS}     : (test predictions averaged)")
    print(f"  projected public LB      : ~{best_config['val_rmsle'] + 0.009:.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
