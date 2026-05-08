"""Phase 16 — Wider MLP on multi-window stack (L23).

L18 was 256-128 — modest capacity. This wider variant tests whether the
original was capacity-limited.

Architecture: 512 → 256 → 128 with stronger L2 (alpha=0.005, 5x L18)
and same QuantileTransformer preprocessing.

Outputs:
    artifacts/submissions/L23_mlp_wider__*.csv
    artifacts/models/mlp_wider.json
    artifacts/models/mlp_wider_test_preds.csv
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
N_SEEDS = 5

MLP_PARAMS = {
    "hidden_layer_sizes": (512, 256, 128),
    "activation": "relu",
    "solver": "adam",
    "alpha": 5e-3,             # 5x L18's 1e-3 — more reg for wider net
    "batch_size": 256,
    "learning_rate_init": 1e-3,
    "max_iter": 200,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 20,
    "tol": 1e-5,
    "verbose": False,
}


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 16 — Wider MLP (512-256-128) on MW stack (L23)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    print(f"  rows: {len(train_stack)}, features: {len(feature_cols)}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    val_idx = np.where(is_val)[0]

    # Preprocess
    banner("Stage 1 — preprocessing")
    qt = QuantileTransformer(
        n_quantiles=1000, output_distribution="normal",
        subsample=20_000, random_state=SEED,
    )
    t0 = time.time()
    X_full_t = qt.fit_transform(X_full).astype(np.float32)
    X_test_t = qt.transform(X_test).astype(np.float32)
    print(f"  done in {time.time() - t0:.1f}s")

    banner(f"Stage 2 — multi-seed bag MLPs ({N_SEEDS} seeds)")
    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS):
        params = {**MLP_PARAMS, "random_state": seed}
        mlp = MLPRegressor(**params)
        t0 = time.time()
        mlp.fit(X_full_t, y_full)
        elapsed = time.time() - t0

        pred_va_log = np.maximum(mlp.predict(X_full_t[val_idx]), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_preds.append(pred_va)
        val_rmsle = rmsle(actual_full[val_idx], pred_va)

        pred_te_log = np.maximum(mlp.predict(X_test_t), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)

        print(f"  seed={seed}  iters={mlp.n_iter_:3d}  fit={elapsed:5.1f}s  "
              f"val={val_rmsle:.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle: {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")
    print(f"  L18 (256-128 MLP) was 0.34587 bagged val for ref")

    assert test_pred_avg.std() > 1.0, f"MLP collapsed (std={test_pred_avg.std():.3f})"

    paths = make_submission(test_ids, test_pred_avg, "L23_mlp_wider")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "mlp_wider_test_preds.csv", index=False
    )

    summary = {
        "params": {k: str(v) for k, v in MLP_PARAMS.items()},
        "averaged_val_rmsle": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds": N_SEEDS,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "mlp_wider.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 16 summary")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}")
    print(f"  L18 ref              : 0.34587")
    print(f"  Submission: {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
