"""Phase 5 prep — Lasso × LightGBM ensemble.

Takes the saved test predictions from Lasso and LightGBM, does an in-bag
val-set optimal-weight search on the held-out 20%, and produces ensemble
submission(s).

Run AFTER both:
  - 04_lasso.py   (writes L1_lasso_greedyfwd test predictions)
  - 04b_lightgbm.py (writes L2_lightgbm test predictions)

It also re-runs both models' val-set predictions to find the optimal weight,
since predictions on the held-out val are needed to set the ensemble weight.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
TRAIN_VAL_SPLIT = 0.80


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 5 ensemble — Lasso × LightGBM weighted average")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real_pruned = pd.read_parquet(OUT_FEATURES / "real_features_pruned.parquet")
    real_full = pd.read_parquet(OUT_FEATURES / "real_features.parquet")

    # selection split (same SEED as both models)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(train_ids))
    n_split = int(len(train_ids) * TRAIN_VAL_SPLIT)
    sel_train_ids = [train_ids[i] for i in perm[:n_split]]
    sel_val_ids = [train_ids[i] for i in perm[n_split:]]

    # ======================================================================
    # Re-train Lasso on selection-train ids, predict on selection-val
    # ======================================================================
    selection_log = json.loads((OUT_MODELS / "lasso_selection.json").read_text())
    alpha_log = json.loads((OUT_MODELS / "lasso_alpha_grid.json").read_text())
    selected_features = selection_log["selected_features_in_order"]
    best_alpha = alpha_log["best_alpha"]["alpha"]
    print(f"  loaded Lasso config: {len(selected_features)} features, alpha={best_alpha}")

    feature_cols_pruned = [c for c in real_pruned.columns if c != "UniqueID"]
    real_pruned_train = (
        real_pruned[real_pruned["UniqueID"].isin(sel_train_ids)]
        .merge(train_df, on="UniqueID")
    )
    real_pruned_val = (
        real_pruned[real_pruned["UniqueID"].isin(sel_val_ids)]
        .merge(train_df, on="UniqueID")
    )

    # use selected feature subset (on the pruned matrix, in the same column order)
    sel_cols = [feature_cols_pruned.index(f) for f in selected_features]
    X_lasso_tr = real_pruned_train[feature_cols_pruned].to_numpy(dtype=np.float64)
    X_lasso_va = real_pruned_val[feature_cols_pruned].to_numpy(dtype=np.float64)
    y_tr_log = np.log1p(real_pruned_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    y_va_actual = real_pruned_val["next_3m_txn_count"].to_numpy()

    # standardize using train stats only
    sc_lasso = StandardScaler().fit(X_lasso_tr)
    X_tr_s = sc_lasso.transform(X_lasso_tr)
    X_va_s = sc_lasso.transform(X_lasso_va)

    lasso_model = Lasso(alpha=best_alpha, max_iter=8000, random_state=SEED)
    lasso_model.fit(X_tr_s[:, sel_cols], y_tr_log)
    lasso_val_log = np.maximum(lasso_model.predict(X_va_s[:, sel_cols]), 0.0)
    lasso_val_pred = np.maximum(np.expm1(lasso_val_log), 0.0)
    lasso_val_rmsle = rmsle(y_va_actual, lasso_val_pred)
    print(f"  Lasso val RMSLE: {lasso_val_rmsle:.5f}")

    # ======================================================================
    # Re-train LightGBM on selection-train ids, predict on selection-val
    # ======================================================================
    lgbm_summary = json.loads((OUT_MODELS / "lgbm_final.json").read_text())
    lgbm_params = lgbm_summary["params"]
    best_iter = lgbm_summary["best_iter"]
    print(f"  loaded LGBM config: {best_iter} iterations")

    feature_cols_full = [c for c in real_full.columns if c != "UniqueID"]
    real_full_train = real_full[real_full["UniqueID"].isin(sel_train_ids)].merge(train_df, on="UniqueID")
    real_full_val = real_full[real_full["UniqueID"].isin(sel_val_ids)].merge(train_df, on="UniqueID")
    X_lgbm_tr = real_full_train[feature_cols_full].to_numpy(dtype=np.float64)
    X_lgbm_va = real_full_val[feature_cols_full].to_numpy(dtype=np.float64)
    y_tr_log_full = np.log1p(real_full_train["next_3m_txn_count"].to_numpy(dtype=np.float64))

    dtr = lgb.Dataset(X_lgbm_tr, label=y_tr_log_full, feature_name=feature_cols_full)
    lgbm_model = lgb.train(lgbm_params, dtr, num_boost_round=best_iter)
    lgbm_val_log = np.maximum(lgbm_model.predict(X_lgbm_va), 0.0)
    lgbm_val_pred = np.maximum(np.expm1(lgbm_val_log), 0.0)
    lgbm_val_rmsle = rmsle(y_va_actual, lgbm_val_pred)
    print(f"  LGBM val RMSLE: {lgbm_val_rmsle:.5f}")

    # ======================================================================
    # Optimal weight search
    # ======================================================================
    banner("Optimal ensemble weight search (val set)")
    weights = np.linspace(0.0, 1.0, 51)
    best_w, best_rmsle = 0.0, float("inf")
    rmsle_curve = []
    for w in weights:
        # blend in count space (more interpretable than log space blending)
        blended = w * lasso_val_pred + (1 - w) * lgbm_val_pred
        score = rmsle(y_va_actual, blended)
        rmsle_curve.append({"w_lasso": float(w), "rmsle": float(score)})
        if score < best_rmsle:
            best_rmsle = score
            best_w = w
    print(f"  best weight: lasso={best_w:.2f}, lgbm={1-best_w:.2f}")
    print(f"  best ensemble val RMSLE: {best_rmsle:.5f}")
    print(f"  Lasso alone:    {lasso_val_rmsle:.5f}")
    print(f"  LGBM alone:     {lgbm_val_rmsle:.5f}")
    print(f"  Improvement:    {min(lasso_val_rmsle, lgbm_val_rmsle) - best_rmsle:+.5f}")

    # ======================================================================
    # Ensemble TEST predictions
    # ======================================================================
    banner("Generate ensemble test predictions")
    lasso_test = pd.read_csv(ROOT / "artifacts" / "submissions" / "L1_lasso_greedyfwd__raw_local.csv")
    lgbm_test = pd.read_csv(ROOT / "artifacts" / "submissions" / "L2_lightgbm__raw_local.csv")
    lasso_test = lasso_test.set_index("UniqueID").reindex(test_ids).reset_index()
    lgbm_test = lgbm_test.set_index("UniqueID").reindex(test_ids).reset_index()

    test_blend = best_w * lasso_test["next_3m_txn_count"].to_numpy() + (1 - best_w) * lgbm_test["next_3m_txn_count"].to_numpy()
    test_blend = np.maximum(test_blend, 0.0)

    paths = make_submission(test_ids, test_blend, "E1_lasso_lgbm_blend")

    summary = {
        "best_w_lasso": float(best_w),
        "best_w_lgbm": float(1 - best_w),
        "ensemble_val_rmsle": float(best_rmsle),
        "lasso_alone_val_rmsle": float(lasso_val_rmsle),
        "lgbm_alone_val_rmsle": float(lgbm_val_rmsle),
        "rmsle_curve": rmsle_curve,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "ensemble_final.json", "w") as f:
        json.dump(summary, f, indent=2)

    banner("Phase 5 ensemble summary")
    print(f"  best weight (Lasso, LGBM)   : ({best_w:.2f}, {1 - best_w:.2f})")
    print(f"  ensemble val RMSLE          : {best_rmsle:.5f}")
    print(f"  Lasso alone val RMSLE       : {lasso_val_rmsle:.5f}")
    print(f"  LGBM alone val RMSLE        : {lgbm_val_rmsle:.5f}")
    print(f"  projected public LB (ens)   : ~{best_rmsle + 0.020:.4f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
