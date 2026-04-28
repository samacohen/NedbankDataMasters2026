"""Phase 4i — LightGBM with Tweedie regression objective.

Tweedie distribution unifies Poisson (count) and Gamma (continuous positive)
distributions, controlled by the variance power p in (1, 2). p=1.5 is a
common default for transaction-count-like data: behaves like Poisson for
small counts and Gamma-ish for the long tail.

Two paths:
  - Tweedie on RAW target (no log1p) — most natural; LGBM directly predicts
    the count's expected value.
  - For diversity vs the L2-on-log models we already have, this is a
    structurally different prediction, typically decorrelating ~0.95-0.98
    with the L2 model.

Pipeline mirrors L7: tune best_iter on 80/20 split, refit on full train across
N seeds, average. Submit.

Outputs:
  artifacts/submissions/L9_tweedie_lgbm__raw_local.csv
  artifacts/submissions/L9_tweedie_lgbm__log1p_zindi.csv
  artifacts/models/tweedie_lgbm.json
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
N_SEEDS = 7
TWEEDIE_VARIANCE_POWER = 1.5

PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": TWEEDIE_VARIANCE_POWER,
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
    banner(f"Phase 4i — LightGBM Tweedie (variance_power={TWEEDIE_VARIANCE_POWER})")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v2.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    sanitized = [slug(c) for c in feature_cols]
    print(f"  features: {len(feature_cols)}")

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    # IMPORTANT: Tweedie predicts on the RAW count scale. No log1p on target.
    y_full = real_train["next_3m_txn_count"].to_numpy(dtype=np.float64)
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]

    # ---- Stage 1: best_iter via single split -----------------------------
    banner("Stage 1 — best_iter via 80/20 split")
    dtr = lgb.Dataset(X_full[train_idx], label=y_full[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_full[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    best_iter = sentinel.best_iteration
    # Tweedie predicts raw counts — clip non-negative
    pred_va = np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)
    sentinel_val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"  best_iter={best_iter}, val_rmsle={sentinel_val_rmsle:.5f}")
    print(f"  vs L7 sentinel (0.37637): improvement {0.37637 - sentinel_val_rmsle:+.5f}")

    # ---- Stage 2: multi-seed bagging on full train -----------------------
    banner(f"Stage 2 — multi-seed bagging on FULL train ({N_SEEDS} seeds)")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        params = {**PARAMS, "seed": seed, "feature_fraction_seed": seed, "bagging_seed": seed}
        dfull = lgb.Dataset(X_full, label=y_full, feature_name=sanitized)
        model = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))

        pred_va = np.maximum(model.predict(X_full[val_idx]), 0.0)
        val_preds.append(pred_va)
        pred_te = np.maximum(model.predict(X_test), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed}  in-bag val rmsle={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L9_tweedie_lgbm")

    summary = {
        "params": PARAMS,
        "tweedie_variance_power": TWEEDIE_VARIANCE_POWER,
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val_rmsle),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "tweedie_lgbm.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4i summary")
    print(f"  best_iter            : {best_iter}")
    print(f"  sentinel val RMSLE   : {sentinel_val_rmsle:.5f}")
    print(f"  averaged val RMSLE   : {val_rmsle_bag:.5f}")
    print(f"  L7 sentinel was      : 0.37637 ({'BETTER' if sentinel_val_rmsle < 0.37637 else 'WORSE'})")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
