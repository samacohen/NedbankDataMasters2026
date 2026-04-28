"""Phase 4f — LightGBM with out-of-fold target encoding for high-cardinality cats.

The current feature matrix represents categoricals via one-hot encoding (~195
columns, mostly sparse). Many of these have low individual gain in LGBM. Target
encoding compresses each high-cardinality categorical into a single numeric
feature: the smoothed mean of log1p(target) per category. This often unlocks
signal that one-hots can't capture cleanly.

Critical: target encoding is computed OUT OF FOLD to prevent leakage. Each
fold's encoding is computed using only the OTHER 4 folds' targets.

Encoded categoricals (re-derived from raw demographics):
  - IncomeCategory          (8 values)
  - OccupationCategory      (~19 values)
  - IndustryCategory        (~18 values)
  - ResidentialCityName     (high cardinality, bucketed)
  - CountryCodeNationality  (many ISO codes)
  - MaritalStatus           (low cardinality but some signal)
  - CustomerBankingType     (3 values)
  - ClientType              (~6 values)

We KEEP the existing one-hot encoded matrix and ADD the target-encoded columns
on top. LGBM will pick whichever is more useful per split.

Outputs:
  artifacts/submissions/L6_lgbm_targetenc__raw_local.csv
  artifacts/submissions/L6_lgbm_targetenc__log1p_zindi.csv
  artifacts/models/lgbm_targetenc.json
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
SMOOTHING = 20.0  # smoothing prior strength (number of "synthetic" customers per category)

CATEGORICALS_TO_ENCODE = [
    "IncomeCategory",
    "OccupationCategory",
    "IndustryCategory",
    "ResidentialCityName",
    "CountryCodeNationality",
    "MaritalStatus",
    "CustomerBankingType",
    "ClientType",
    "CustomerOnboardingChannel",
    "CertificationTypeDescription",
]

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


def smooth_mean(group_mean: pd.Series, group_count: pd.Series, prior: float, smoothing: float) -> pd.Series:
    """Smoothed target encoding: weighted average of group mean and global prior."""
    return (group_count * group_mean + smoothing * prior) / (group_count + smoothing)


def main() -> None:
    banner("Phase 4f — LightGBM with out-of-fold target encoding")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    demo = data["demo"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]

    # --- Attach raw categoricals to feature matrix ------------------------
    demo_cats = demo[["UniqueID"] + CATEGORICALS_TO_ENCODE].copy()
    for c in CATEGORICALS_TO_ENCODE:
        demo_cats[c] = demo_cats[c].fillna("MISSING").astype(str)

    real_with_cats = real.merge(demo_cats, on="UniqueID", how="left")
    real_train = real_with_cats[real_with_cats["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real_with_cats[real_with_cats["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    print(f"  train rows: {len(real_train)}, test rows: {len(real_test)}")
    print(f"  numeric features: {len(feature_cols)}")
    print(f"  categoricals to target-encode: {CATEGORICALS_TO_ENCODE}")

    y_full = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = real_train["next_3m_txn_count"].to_numpy()

    # --- Build out-of-fold target encoding -------------------------------
    banner("Building out-of-fold target encoding (5-fold)")
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # Initialize OOF encoded columns (filled per fold)
    encoded_train = pd.DataFrame(index=real_train.index)
    encoded_test = pd.DataFrame(index=real_test.index)

    fold_indices = list(kf.split(real_train))

    for cat in CATEGORICALS_TO_ENCODE:
        train_cat_values = real_train[cat].to_numpy()
        test_cat_values = real_test[cat].to_numpy()
        oof_encoded = np.zeros(len(real_train))
        global_prior = float(np.mean(y_full))

        # OOF encoding for train
        for fold, (tr_idx, va_idx) in enumerate(fold_indices):
            fold_train = pd.DataFrame(
                {"cat": train_cat_values[tr_idx], "target_log": y_full[tr_idx]}
            )
            agg = fold_train.groupby("cat")["target_log"].agg(["mean", "count"])
            mapping = smooth_mean(agg["mean"], agg["count"], global_prior, SMOOTHING).to_dict()
            for j in va_idx:
                oof_encoded[j] = mapping.get(train_cat_values[j], global_prior)

        encoded_train[f"te_{slug(cat)}"] = oof_encoded

        # for test: use ALL train data (no fold split, since test is held out anyway)
        full_train_df = pd.DataFrame(
            {"cat": train_cat_values, "target_log": y_full}
        )
        agg_full = full_train_df.groupby("cat")["target_log"].agg(["mean", "count"])
        mapping_full = smooth_mean(agg_full["mean"], agg_full["count"], global_prior, SMOOTHING).to_dict()
        encoded_test[f"te_{slug(cat)}"] = [mapping_full.get(v, global_prior) for v in test_cat_values]

        n_unique = len(set(train_cat_values))
        print(
            f"  {cat:35s}  unique={n_unique:4d}  "
            f"oof mean={oof_encoded.mean():.3f}  "
            f"oof std={oof_encoded.std():.3f}"
        )

    # --- Combine encoded + numeric features -------------------------------
    full_train_X = pd.concat(
        [real_train[feature_cols].reset_index(drop=True), encoded_train.reset_index(drop=True)],
        axis=1,
    )
    full_test_X = pd.concat(
        [real_test[feature_cols].reset_index(drop=True), encoded_test.reset_index(drop=True)],
        axis=1,
    )
    all_features = list(full_train_X.columns)
    sanitized_all = [slug(c) for c in all_features]

    X_full = full_train_X.to_numpy(dtype=np.float64)
    X_test = full_test_X.to_numpy(dtype=np.float64)

    print(f"\n  combined feature matrix: {X_full.shape} ({len(all_features)} columns)")

    # --- Run 5-fold CV with the augmented features ------------------------
    banner(f"5-fold CV LightGBM with target-encoded features ({len(all_features)} cols)")
    oof_preds = np.zeros(len(real_train))
    test_preds = []
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(fold_indices, 1):
        X_tr, X_va = X_full[tr_idx], X_full[va_idx]
        y_tr, y_va = y_full[tr_idx], y_full[va_idx]
        actual_va = actual_full[va_idx]
        params = {
            **TUNED_PARAMS,
            "seed": SEED + fold,
            "feature_fraction_seed": SEED + fold,
            "bagging_seed": SEED + fold,
        }
        dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=sanitized_all)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=sanitized_all)
        model = lgb.train(
            params, dtr,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dva], valid_names=["val"],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_iter = model.best_iteration

        pred_va_log = np.maximum(model.predict(X_va, num_iteration=best_iter), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        oof_preds[va_idx] = pred_va
        fold_rmsle = rmsle(actual_va, pred_va)

        pred_te_log = np.maximum(model.predict(X_test, num_iteration=best_iter), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)

        fold_scores.append({"fold": fold, "best_iter": int(best_iter), "val_rmsle": float(fold_rmsle)})
        print(f"  fold {fold}: best_iter={best_iter:5d}  val_rmsle={fold_rmsle:.5f}")

    fold_mean = float(np.mean([f["val_rmsle"] for f in fold_scores]))
    fold_std = float(np.std([f["val_rmsle"] for f in fold_scores]))
    oof_rmsle = rmsle(actual_full, oof_preds)

    test_pred_avg = np.mean(test_preds, axis=0)
    print(
        f"\n  fold-mean val RMSLE : {fold_mean:.5f} ± {fold_std:.5f}"
    )
    print(f"  OOF RMSLE           : {oof_rmsle:.5f}")
    print(
        f"  test pred stats     : min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
        f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}"
    )

    paths = make_submission(test_ids, test_pred_avg, "L6_lgbm_targetenc")

    # check feature importance for target-encoded columns
    imp_cols = [c for c in all_features if c.startswith("te_")]
    print(f"\n  target-encoded columns added: {len(imp_cols)}")

    # save
    summary = {
        "categoricals": CATEGORICALS_TO_ENCODE,
        "smoothing": SMOOTHING,
        "n_folds": N_FOLDS,
        "params": TUNED_PARAMS,
        "fold_scores": fold_scores,
        "fold_mean_val_rmsle": fold_mean,
        "fold_std_val_rmsle": fold_std,
        "oof_rmsle": float(oof_rmsle),
        "n_features": len(all_features),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    pd.DataFrame(
        {"UniqueID": real_train["UniqueID"].to_numpy(), "oof_pred": oof_preds, "actual": actual_full}
    ).to_csv(OUT_MODELS / "lgbm_targetenc_oof.csv", index=False)
    with open(OUT_MODELS / "lgbm_targetenc.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 4f summary")
    print(f"  features used        : {len(all_features)} ({len(imp_cols)} target-encoded)")
    print(f"  fold-mean val RMSLE  : {fold_mean:.5f}")
    print(f"  OOF RMSLE            : {oof_rmsle:.5f}")
    print(f"  Projected public LB  : ~{oof_rmsle + 0.009:.4f}")
    print(f"  Top 25 cutoff        : 0.379")
    print(f"  Gap to top 25        : {(oof_rmsle + 0.009) - 0.379:+.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
