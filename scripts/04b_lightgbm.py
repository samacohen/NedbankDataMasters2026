"""Phase 4b — LightGBM pivot (conditional on Lasso underperforming).

Triggered when Lasso's projected public LB is within 0.02 of B2 carry-forward
(0.503), indicating the linear model has hit its non-linearity ceiling.

Methodology:

  1. Train on REAL features × actual train target (Train.csv).
  2. 80/20 customer-level holdout for early stopping.
  3. After early stopping, refit on FULL train data with the optimal n_iterations.
  4. Predict on test customers.
  5. Save dual-format submission.

Hyperparameters: defensible LightGBM defaults — no heavy tuning to keep this
within the time budget.

Outputs:
  artifacts/models/lgbm_final.json
  artifacts/submissions/L2_lightgbm__raw_local.csv
  artifacts/submissions/L2_lightgbm__log1p_zindi.csv
"""

from __future__ import annotations

import json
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
TRAIN_VAL_SPLIT = 0.80

PARAMS = {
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
MAX_ROUNDS = 5000
EARLY_STOPPING = 100


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 4b: LightGBM pivot")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    # Use the UNPRUNED real features — LightGBM doesn't care about
    # multicollinearity and keeping all features lets it find tree-splittable
    # interactions we may have unintentionally pruned.
    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]
    # LightGBM rejects special JSON characters in feature names — sanitize.
    import re

    def _slug(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]", "_", s)

    sanitized_cols = [_slug(c) for c in feature_cols]
    print(f"  features: {len(feature_cols)} (names sanitized for LightGBM)")

    # Train data: real features × actual train target
    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_train_full = real_train[feature_cols].to_numpy(dtype=np.float64)
    y_train_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    X_test = real_test[feature_cols].to_numpy(dtype=np.float64)

    # 80/20 customer-level split for early stopping
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(real_train))
    n_split = int(len(real_train) * TRAIN_VAL_SPLIT)
    train_idx, val_idx = perm[:n_split], perm[n_split:]
    X_tr, X_va = X_train_full[train_idx], X_train_full[val_idx]
    y_tr, y_va = y_train_full[train_idx], y_train_full[val_idx]
    actual_va = real_train.iloc[val_idx]["next_3m_txn_count"].to_numpy()

    print(f"  train fold: {len(X_tr)}, val fold: {len(X_va)}")

    # --- Train with early stopping ----------------------------------------
    banner("Train LightGBM with early stopping on val")
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized_cols)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=sanitized_cols)

    es_model = lgb.train(
        PARAMS,
        dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dtr, dva],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(100),
        ],
    )

    best_iter = es_model.best_iteration
    print(f"\n  best iteration: {best_iter}")

    val_pred_log = np.maximum(es_model.predict(X_va, num_iteration=best_iter), 0.0)
    val_pred = np.maximum(np.expm1(val_pred_log), 0.0)
    val_rmsle = rmsle(actual_va, val_pred)
    print(f"  HELD-OUT 20% val RMSLE: {val_rmsle:.5f}")
    print(f"  baseline B2 actual_train was 0.4826; Lasso target was 0.46")

    # --- Refit on FULL train data with best_iter -------------------------
    banner("Refit on full train data")
    dfull = lgb.Dataset(X_train_full, label=y_train_full, feature_name=sanitized_cols)
    final_model = lgb.train(
        PARAMS,
        dfull,
        num_boost_round=int(best_iter * 1.05),  # small headroom since full data is bigger
    )

    train_pred_log = np.maximum(final_model.predict(X_train_full), 0.0)
    train_pred = np.maximum(np.expm1(train_pred_log), 0.0)
    train_rmsle = rmsle(real_train["next_3m_txn_count"], train_pred)
    print(f"  in-sample train RMSLE: {train_rmsle:.5f}")

    test_pred_log = np.maximum(final_model.predict(X_test), 0.0)
    test_pred = np.maximum(np.expm1(test_pred_log), 0.0)
    print(
        f"  test pred stats: min={test_pred.min():.2f} max={test_pred.max():.2f} "
        f"mean={test_pred.mean():.2f} median={np.median(test_pred):.2f}"
    )

    # --- Feature importance ----------------------------------------------
    banner("Top 30 features by gain")
    # map sanitized names back to originals for the importance report
    name_map = dict(zip(sanitized_cols, feature_cols))
    importance = pd.DataFrame(
        {
            "feature": [name_map[n] for n in final_model.feature_name()],
            "gain": final_model.feature_importance(importance_type="gain"),
            "split": final_model.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    print(importance.head(30).to_string(index=False))
    importance.to_csv(OUT_MODELS / "lgbm_feature_importance.csv", index=False)

    # --- Submission --------------------------------------------------------
    banner("Generate submission")
    paths = make_submission(real_test["UniqueID"].tolist(), test_pred, "L2_lightgbm")

    # --- Summary -----------------------------------------------------------
    summary = {
        "params": PARAMS,
        "best_iter": int(best_iter),
        "heldout_val_rmsle": float(val_rmsle),
        "insample_train_rmsle": float(train_rmsle),
        "projected_public_lb": float(val_rmsle + 0.020),
        "n_features": len(feature_cols),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lgbm_final.json", "w") as f:
        json.dump(summary, f, indent=2)

    banner("Phase 4b summary")
    print(f"  best iter             : {best_iter}")
    print(f"  held-out val RMSLE    : {val_rmsle:.5f}")
    print(f"  in-sample train RMSLE : {train_rmsle:.5f}")
    print(f"  projected public LB   : ~{val_rmsle + 0.020:.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
