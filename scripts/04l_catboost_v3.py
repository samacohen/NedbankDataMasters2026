"""Phase 4l — CatBoost on v2 features for ensemble diversity.

CatBoost uses oblivious decision trees (symmetric trees), which produce a
different decision boundary than LGBM's leaf-wise growth. Even when val RMSLE
is similar, CatBoost predictions are decorrelated enough from LGBM that an
ensemble usually improves.

Pipeline:
  1. Tune `best_iter` on a single 80/20 split (sanity).
  2. Refit on full train across N seeds with best_iter * 1.05.
  3. Average test predictions.
  4. Submit + save predictions for ensembling.

Outputs:
  artifacts/submissions/L12_catboost_v3__raw_local.csv
  artifacts/submissions/L12_catboost_v3__log1p_zindi.csv
  artifacts/models/catboost_v2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
TRAIN_VAL_SPLIT = 0.80
MAX_ITER = 6000
EARLY_STOPPING = 200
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
    banner("Phase 4l — CatBoost on v2 features")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_v3.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    print(f"  features: {len(feature_cols)}")

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    # ---- Stage 1: best_iter via single split ----------------------------
    banner("Stage 1 — find best_iter via 80/20 split")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]

    model = CatBoostRegressor(iterations=MAX_ITER, **CB_PARAMS)
    model.fit(
        X_full[train_idx], y_full[train_idx],
        eval_set=(X_full[val_idx], y_full[val_idx]),
        early_stopping_rounds=EARLY_STOPPING,
        verbose=False,
    )
    best_iter = model.get_best_iteration()
    pred_va_log = np.maximum(model.predict(X_full[val_idx]), 0.0)
    pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
    val_rmsle = rmsle(actual_full[val_idx], pred_va)
    print(f"  best_iter={best_iter}, val_rmsle={val_rmsle:.5f}")

    # ---- Stage 2: multi-seed bagging refit on FULL train ----------------
    banner(f"Stage 2 — multi-seed bagging on FULL train ({N_SEEDS} seeds)")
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
        print(f"  seed={seed}  in-bag val rmsle={rmsle(actual_full[val_idx], pred_va):.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L12_catboost_v3")

    # save raw test preds for ensembling
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "catboost_test_preds.csv", index=False
    )

    summary = {
        "params": CB_PARAMS,
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(val_rmsle),
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "catboost_v3.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4l summary")
    print(f"  best_iter            : {best_iter}")
    print(f"  sentinel val RMSLE   : {val_rmsle:.5f}")
    print(f"  averaged val RMSLE   : {val_rmsle_bag:.5f}")
    print(f"  L7 LGBM was          : 0.376 sentinel")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
