"""Phase 4e — LightGBM with 5-fold CV + fold averaging.

The cleanest variance-reduction move:

  1. 5-fold customer-level CV. Each fold: train on 80%, validate on 20%.
  2. Each fold uses the tuned hyperparameters from 04c.
  3. Each fold's model predicts on TEST and on its OWN val fold (out-of-fold
     predictions, OOF).
  4. The 5 test-prediction sets are averaged → final test prediction.
  5. The OOF predictions concatenated give us a clean held-out RMSLE estimate
     across ALL 8,360 train customers (not just 1,672).
  6. Combine with the top-K subset from 04d for best-of-both worlds.

Submit the averaged test predictions.

Outputs:
  artifacts/models/lgbm_kfold.json
  artifacts/submissions/L5_lgbm_kfold__raw_local.csv
  artifacts/submissions/L5_lgbm_kfold__log1p_zindi.csv
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_FOLDS = 5
MAX_ROUNDS = 6000
EARLY_STOPPING = 150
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
    banner("Phase 4e — LightGBM 5-fold CV + fold averaging")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]

    # use top-K=300 features from 04d if available
    topk_path = OUT_MODELS / "lgbm_topk_features.json"
    if topk_path.exists():
        topk = json.loads(topk_path.read_text())
        feature_subset = topk["features_in_order"]
        print(f"  using top-K={len(feature_subset)} from 04d")
    else:
        feature_subset = feature_cols
        print(f"  top-K not found, using all {len(feature_cols)} features")

    sub_idx = [feature_cols.index(f) for f in feature_subset]
    sanitized = [slug(f) for f in feature_subset]

    real_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_full = real_train[feature_subset].to_numpy(dtype=np.float64)
    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()
    X_test = real_test[feature_subset].to_numpy(dtype=np.float64)

    # 5-fold CV
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof_preds = np.zeros(len(real_train))
    test_preds = []
    fold_scores = []

    banner(f"Running {N_FOLDS}-fold CV")
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_full), 1):
        X_tr, X_va = X_full[tr_idx], X_full[va_idx]
        y_tr, y_va = y_full[tr_idx], y_full[va_idx]
        actual_va = actual_full[va_idx]

        params = {
            **TUNED_PARAMS,
            "seed": SEED + fold,
            "feature_fraction_seed": SEED + fold,
            "bagging_seed": SEED + fold,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=sanitized)
        model = lgb.train(
            params, dtr,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_iter = model.best_iteration

        # out-of-fold preds
        pred_va_log = np.maximum(model.predict(X_va, num_iteration=best_iter), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        oof_preds[va_idx] = pred_va
        fold_rmsle = rmsle(actual_va, pred_va)

        # test preds
        pred_te_log = np.maximum(model.predict(X_test, num_iteration=best_iter), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)

        fold_scores.append(
            {"fold": fold, "best_iter": int(best_iter), "val_rmsle": float(fold_rmsle), "n_train": len(tr_idx), "n_val": len(va_idx)}
        )
        print(f"  fold {fold}: best_iter={best_iter:5d}  val_rmsle={fold_rmsle:.5f}  (n_train={len(tr_idx)})")

    # OOF score across all train customers
    oof_rmsle = rmsle(actual_full, oof_preds)
    fold_mean = float(np.mean([f["val_rmsle"] for f in fold_scores]))
    fold_std = float(np.std([f["val_rmsle"] for f in fold_scores]))

    banner("CV summary")
    print(f"  fold-mean val RMSLE : {fold_mean:.5f} ± {fold_std:.5f}")
    print(f"  OOF RMSLE (all 8360): {oof_rmsle:.5f}")
    print(f"  This is a more stable estimate than the single 80/20 split.")

    # average test predictions across folds
    test_pred_avg = np.mean(test_preds, axis=0)
    print(
        f"\n  averaged test preds: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
        f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}"
    )

    paths = make_submission(test_ids, test_pred_avg, "L5_lgbm_kfold")

    summary = {
        "n_folds": N_FOLDS,
        "params": TUNED_PARAMS,
        "fold_scores": fold_scores,
        "fold_mean_val_rmsle": fold_mean,
        "fold_std_val_rmsle": fold_std,
        "oof_rmsle": float(oof_rmsle),
        "n_features": len(feature_subset),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    # save OOF predictions for downstream stacking
    pd.DataFrame(
        {"UniqueID": real_train["UniqueID"].to_numpy(), "oof_pred": oof_preds, "actual": actual_full}
    ).to_csv(OUT_MODELS / "lgbm_kfold_oof.csv", index=False)
    with open(OUT_MODELS / "lgbm_kfold.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4e summary")
    print(f"  features used        : {len(feature_subset)}")
    print(f"  fold-mean val RMSLE  : {fold_mean:.5f}")
    print(f"  OOF RMSLE            : {oof_rmsle:.5f}")
    print(f"  vs single-split val  : 0.38185 (k=300 from 04d)")
    print(f"  Projected public LB  : ~{oof_rmsle + 0.009:.4f}")
    print(f"  Top 25 cutoff        : 0.379")
    print(f"  Gap to top 25        : {(oof_rmsle + 0.009) - 0.379:+.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
