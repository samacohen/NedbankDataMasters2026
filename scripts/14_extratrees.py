"""Phase 14 — ExtraTreesRegressor on multi-window stack (L21).

Different tree-building algorithm: ExtraTrees uses RANDOM split thresholds
(not optimal). This is fundamentally different from LGBM/XGB/CatBoost which
greedily optimize splits. Decorrelation typically 0.93-0.97 vs gradient
boosted trees.

Pipeline mirrors L14: train on full MW stack, eval sentinel on 2015_10
window. Multi-seed via different random_state.

Outputs:
    artifacts/submissions/L21_extratrees__*.csv
    artifacts/models/extratrees.json
    artifacts/models/extratrees_test_preds.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_SEEDS = 3  # ET is slow; 3 seeds is enough for variance reduction

ET_PARAMS = {
    "n_estimators": 500,
    "max_depth": 15,
    "min_samples_leaf": 20,
    "min_samples_split": 40,
    "max_features": 0.7,
    "bootstrap": True,
    "n_jobs": -1,
}


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 14 — ExtraTrees on MW stack (L21)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    print(f"  rows: {len(train_stack)}, features: {len(feature_cols)}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float32)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float32)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    val_idx = np.where(is_val)[0]

    banner(f"Multi-seed bag ({N_SEEDS} seeds, n_estimators={ET_PARAMS['n_estimators']})")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        params = {**ET_PARAMS, "random_state": seed}
        et = ExtraTreesRegressor(**params)
        t0 = time.time()
        et.fit(X_full, y_full)
        elapsed = time.time() - t0

        pred_va_log = np.maximum(et.predict(X_full[val_idx]), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_preds.append(pred_va)
        val_rmsle = rmsle(actual_full[val_idx], pred_va)

        pred_te_log = np.maximum(et.predict(X_test), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)
        print(f"  seed={seed}  fit={elapsed:5.1f}s  in-bag val rmsle={val_rmsle:.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")

    paths = make_submission(test_ids, test_pred_avg, "L21_extratrees")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "extratrees_test_preds.csv", index=False
    )

    summary = {
        "params": ET_PARAMS,
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "extratrees.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 14 summary")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L14 (LGBM-MW) ref    : 0.303 in-bag")
    print(f"  Submission: {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
