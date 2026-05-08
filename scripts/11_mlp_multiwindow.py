"""Phase 11 — MLP on multi-window stacked features (L18).

The 6-model GBM ensemble (E22 = 0.3797) is approaching saturation. All GBMs
share the same fundamental inductive bias (axis-aligned splits on
quantile-binned features). Multi-window decorrelates within that paradigm
but caps somewhere near where we are now.

To break further we need a model class with a GENUINELY DIFFERENT inductive
bias. MLPs build smooth, continuous decision surfaces from feature
interactions — fundamentally different from trees. Empirically they sit at
0.92-0.95 Pearson with GBMs (vs 0.96-0.99 within GBM family). Even a
mediocre MLP standalone can give a 0.001-0.003 LB lift in ensemble.

Design
------
- Training data: multi-window stack (42k rows, same as L14/L16/L17) — gives
  the MLP the same data benefit our best GBMs got.
- Preprocessing: QuantileTransformer to standard normal — handles the heavy
  tails of count/amount features without information loss. NNs need this.
- Architecture: 256 → 128 → 1 with ReLU, dropout-equivalent via L2 (alpha=0.001).
  Modest size — 465 features × 256 = 119k params at first layer; with 42k
  training rows that's a healthy data:param ratio.
- Loss: MSE on log1p(target) — same target transform as GBMs, so predictions
  are directly comparable for ensembling.
- Multi-seed: 5 MLPs with different init seeds, average predictions.

Outputs
-------
    artifacts/submissions/L18_mlp_mw__raw_local.csv
    artifacts/submissions/L18_mlp_mw__log1p_zindi.csv
    artifacts/models/mlp_multiwindow.json
    artifacts/models/mlp_mw_test_preds.csv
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
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,                 # L2 regularization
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
    banner("Phase 11 — MLP on multi-window stack (L18)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")

    feature_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    print(f"  stacked train rows : {len(train_stack)}")
    print(f"  test rows          : {len(test_feats)}")
    print(f"  features           : {len(feature_cols)}")

    test_ids = test_feats["UniqueID"].astype(str).tolist()

    X_full = train_stack[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_stack["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_stack["next_3m_txn_count"].to_numpy()
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)

    # ---- Preprocess: QuantileTransformer to normal ---------------------
    # Use 1000 quantiles which is fine for 42k samples; suppresses outliers.
    banner("Stage 1 — preprocessing (QuantileTransformer to normal)")
    qt = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="normal",
        subsample=20_000,
        random_state=SEED,
    )
    t0 = time.time()
    X_full_t = qt.fit_transform(X_full).astype(np.float32)
    X_test_t = qt.transform(X_test).astype(np.float32)
    print(f"  fit + transform in {time.time() - t0:.1f}s")
    print(f"  X_full transformed: shape={X_full_t.shape} "
          f"mean={X_full_t.mean():.3f} std={X_full_t.std():.3f}")
    print(f"  X_test transformed: shape={X_test_t.shape} "
          f"mean={X_test_t.mean():.3f} std={X_test_t.std():.3f}")

    is_val = (train_stack["window_label"] == "2015_10").to_numpy()
    val_idx = np.where(is_val)[0]

    # ---- Sentinel — single MLP for sanity --------------------------------
    banner(f"Stage 2 — multi-seed bag MLPs ({N_SEEDS} seeds)")
    test_preds = []
    val_preds_for_eval = []
    for seed in range(N_SEEDS):
        params = {**MLP_PARAMS, "random_state": seed}
        mlp = MLPRegressor(**params)
        t0 = time.time()
        mlp.fit(X_full_t, y_full)
        elapsed = time.time() - t0

        pred_va_log = np.maximum(mlp.predict(X_full_t[val_idx]), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_preds_for_eval.append(pred_va)
        val_rmsle = rmsle(actual_full[val_idx], pred_va)

        pred_te_log = np.maximum(mlp.predict(X_test_t), 0.0)
        pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
        test_preds.append(pred_te)

        n_iter = mlp.n_iter_
        print(f"  seed={seed}  iters={n_iter:3d}  fit={elapsed:5.1f}s  "
              f"in-bag val rmsle (2015_10)={val_rmsle:.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds_for_eval, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)

    print(f"\n  averaged in-bag val rmsle (2015_10): {val_rmsle_bag:.5f}")
    print(f"  averaged test pred: min={test_pred_avg.min():.2f} "
          f"max={test_pred_avg.max():.2f} mean={test_pred_avg.mean():.2f} "
          f"median={np.median(test_pred_avg):.2f}")
    print(f"  L14 (LGBM-MW) bagged val was 0.303 (in-bag) — for reference")

    # sanity: predictions should be non-degenerate
    assert test_pred_avg.std() > 1.0, (
        f"test pred std={test_pred_avg.std():.3f} — MLP collapsed?"
    )

    paths = make_submission(test_ids, test_pred_avg, "L18_mlp_mw")

    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "mlp_mw_test_preds.csv", index=False
    )

    summary = {
        "params": {k: str(v) for k, v in MLP_PARAMS.items()},
        "averaged_in_bag_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS,
        "stacked_train_rows": int(len(train_stack)),
        "preprocessing": "QuantileTransformer(output_distribution='normal', n_quantiles=1000)",
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "mlp_multiwindow.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 11 summary")
    print(f"  features used        : {len(feature_cols)}")
    print(f"  bagged val RMSLE     : {val_rmsle_bag:.5f}  (in-bag, on 2015_10)")
    print(f"  GBM-MW reference (L14): 0.303 in-bag")
    print(f"\n  Sam: check correlation w/ GBMs, then ensemble decision")
    print(f"  Submission: {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
