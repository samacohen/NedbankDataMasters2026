"""Phase 29 — Retrain MLP-MW with arp_pred (L18arp).

E111 (full GBM AR(p) ensemble) beat E27 by 0.00035 on LB. AR(p) feature path
is alive. Adding the same signal to the only base model that didn't get it.

Mirrors 11_mlp_multiwindow.py exactly except:
  - One extra feature (arp_pred merged on UniqueID + cutoff)
  - Output filename suffixed `_arp` (L18arp)

The QuantileTransformer handles arp_pred's heavy tail same as other features.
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
OUT_SUBS = ROOT / "artifacts" / "submissions"

SEED = 42
N_SEEDS = 5

MLP_PARAMS = {
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,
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
    banner("Phase 29 — MLP-MW + arp_pred (L18arp)")

    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")
    train_stack["UniqueID"] = train_stack["UniqueID"].astype(str)
    test_feats["UniqueID"] = test_feats["UniqueID"].astype(str)

    arp = pd.read_parquet(OUT_FEATURES / "arp_features.parquet")
    arp["UniqueID"] = arp["UniqueID"].astype(str)

    for df in (train_stack, test_feats):
        df["cutoff_year"] = df["cutoff_year"].astype(np.int64)
        df["cutoff_month"] = df["cutoff_month"].astype(np.int64)

    train_arp = train_stack.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )
    test_arp = test_feats.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )
    n_missing = train_arp["arp_pred"].isna().sum() + test_arp["arp_pred"].isna().sum()
    if n_missing > 0:
        med = float(arp["arp_pred"].median())
        train_arp["arp_pred"] = train_arp["arp_pred"].fillna(med)
        test_arp["arp_pred"] = test_arp["arp_pred"].fillna(med)
        print(f"  WARN: filled {n_missing} missing arp_pred with median={med:.2f}")

    feature_cols = [
        c for c in train_arp.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    assert "arp_pred" in feature_cols
    print(f"  features: {len(feature_cols)} (was 465, +arp_pred)")
    print(f"  train rows: {len(train_arp)}, test rows: {len(test_arp)}")

    test_ids = test_arp["UniqueID"].tolist()
    X_full = train_arp[feature_cols].to_numpy(dtype=np.float64)
    y_full = np.log1p(train_arp["next_3m_txn_count"].to_numpy(dtype=np.float64))
    actual_full = train_arp["next_3m_txn_count"].to_numpy()
    X_test = test_arp[feature_cols].to_numpy(dtype=np.float64)

    banner("Stage 1 — QuantileTransformer to normal")
    qt = QuantileTransformer(
        n_quantiles=1000,
        output_distribution="normal",
        subsample=20_000,
        random_state=SEED,
    )
    t0 = time.time()
    X_full_t = qt.fit_transform(X_full).astype(np.float32)
    X_test_t = qt.transform(X_test).astype(np.float32)
    print(f"  fit+transform in {time.time()-t0:.1f}s")
    print(f"  X_full_t: mean={X_full_t.mean():.3f} std={X_full_t.std():.3f}")
    arp_idx = feature_cols.index("arp_pred")
    print(f"  arp_pred (after transform): mean={X_full_t[:, arp_idx].mean():+.3f} "
          f"std={X_full_t[:, arp_idx].std():.3f}")

    is_val = (train_arp["window_label"] == "2015_10").to_numpy()
    val_idx = np.where(is_val)[0]

    banner(f"Stage 2 — multi-seed bag MLPs ({N_SEEDS} seeds)")
    test_preds = []
    val_preds_for_eval = []
    for seed in range(N_SEEDS):
        params = {**MLP_PARAMS, "random_state": seed}
        mlp = MLPRegressor(**params)
        t0 = time.time()
        mlp.fit(X_full_t, y_full)
        elapsed = time.time() - t0

        pred_va = np.maximum(np.expm1(np.maximum(mlp.predict(X_full_t[val_idx]), 0.0)), 0.0)
        val_preds_for_eval.append(pred_va)
        val_rmsle = rmsle(actual_full[val_idx], pred_va)

        pred_te = np.maximum(np.expm1(np.maximum(mlp.predict(X_test_t), 0.0)), 0.0)
        test_preds.append(pred_te)

        n_iter = mlp.n_iter_
        print(f"  seed={seed}  iters={n_iter:3d}  fit={elapsed:5.1f}s  "
              f"in-bag val rmsle (2015_10)={val_rmsle:.5f}")

    test_pred_avg = np.mean(test_preds, axis=0)
    val_pred_avg = np.mean(val_preds_for_eval, axis=0)
    val_rmsle_bag = rmsle(actual_full[val_idx], val_pred_avg)
    print(f"\n  averaged val rmsle (2015_10): {val_rmsle_bag:.5f}")
    print(f"  test pred: min={test_pred_avg.min():.2f} max={test_pred_avg.max():.2f} "
          f"mean={test_pred_avg.mean():.2f} median={np.median(test_pred_avg):.2f}")

    assert test_pred_avg.std() > 1.0, (
        f"test pred std={test_pred_avg.std():.3f} — MLP collapsed?"
    )

    paths = make_submission(test_ids, test_pred_avg, "L18arp_mlp_mw")
    pd.DataFrame({"UniqueID": test_ids, "pred": test_pred_avg}).to_csv(
        OUT_MODELS / "mlp_mw_arp_test_preds.csv", index=False
    )

    # Sanity vs cached non-arp MLP
    try:
        cached = pd.read_csv(OUT_SUBS / "L18_mlp_mw__raw_local.csv")["next_3m_txn_count"].to_numpy()
        r = float(np.corrcoef(test_pred_avg, cached)[0, 1])
        diff_mean = float((test_pred_avg - cached).mean())
        print(f"\n  L18arp vs L18  r={r:.5f}  mean_diff={diff_mean:+.3f}")
    except Exception as e:
        r, diff_mean = None, None
        print(f"  could not corr vs cached: {e}")

    summary = {
        "params": {k: str(v) for k, v in MLP_PARAMS.items()},
        "averaged_val_rmsle_2015_10": float(val_rmsle_bag),
        "n_features": len(feature_cols),
        "n_seeds_bag": N_SEEDS,
        "test_pred_mean": float(test_pred_avg.mean()),
        "test_pred_max": float(test_pred_avg.max()),
        "corr_vs_cached": r,
        "mean_diff_vs_cached": diff_mean,
    }
    with open(OUT_MODELS / "mlp_mw_arp.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 29 done")


if __name__ == "__main__":
    main()
