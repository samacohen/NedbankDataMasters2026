"""Phase 4 v2 — Lasso refit with feature winsorization + RobustScaler.

Root cause of v1 failure: a few features (notably `int_bal_to_amount3m`) had
extreme outliers (max 1.7e14) due to divide-by-near-zero in interaction
construction. Combined with the standard scaler's mean/std, this gave a few
test customers absurd standardized z-scores, which the linear model amplified
into multi-million-transaction predictions.

Fix:
  1. Winsorize each feature at [0.5%, 99.5%] using train-set percentiles
     (test gets clipped to the same bounds — no leakage).
  2. Use RobustScaler (median/IQR) instead of StandardScaler — robust to
     residual outliers.
  3. Reuse the selected features and alpha from v1's greedy forward result
     (the SELECTION ranking is still correct, only the coefficient fit was bad).

Also: re-tune alpha on the cleaned features since the optimal alpha changes
when feature scales change.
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
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ROOT,
    build_synthetic_holdout,
    load_all,
    make_submission,
    rmsle,
)

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

SEED = 42
TRAIN_VAL_SPLIT = 0.80
WINSOR_LOW = 0.005
WINSOR_HIGH = 0.995
ALPHA_GRID = np.logspace(-4, 0.5, 25)
MIN_IMPROVEMENT = 0.0005  # truncate greedy selection where step-to-step val_rmse improvement first drops below this


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def fit_winsor_bounds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.quantile(X, WINSOR_LOW, axis=0)
    hi = np.quantile(X, WINSOR_HIGH, axis=0)
    return lo, hi


def apply_winsor(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.clip(X, lo, hi)


def main() -> None:
    banner("Phase 4 v2 — Lasso with winsorization + RobustScaler")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    txn = data["txn"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()

    real = pd.read_parquet(OUT_FEATURES / "real_features_pruned.parquet")
    synth = pd.read_parquet(OUT_FEATURES / "synthetic_features_pruned.parquet")
    feature_cols = [c for c in real.columns if c != "UniqueID"]

    selection_log = json.loads((OUT_MODELS / "lasso_selection.json").read_text())
    full_selected_features = selection_log["selected_features_in_order"]
    history = selection_log["selection_history"]

    # Truncate at first step where val_rmse improvement < MIN_IMPROVEMENT
    truncate_at = len(history)  # default: keep all
    prev = float("inf")
    for h in history:
        improvement = prev - h["val_rmse_log1p"]
        if h["step"] > 2 and improvement < MIN_IMPROVEMENT:
            truncate_at = h["step"] - 1  # last good step
            print(
                f"  TRUNCATING at step {truncate_at}: improvement at step {h['step']} "
                f"was {improvement:.5f} < threshold {MIN_IMPROVEMENT:.4f}"
            )
            break
        prev = h["val_rmse_log1p"]

    selected_features = full_selected_features[:truncate_at]
    selected_idx = [feature_cols.index(f) for f in selected_features]
    print(
        f"  features: {len(feature_cols)} total → "
        f"{len(full_selected_features)} selected by greedy → "
        f"{len(selected_features)} after MIN_IMPROVEMENT={MIN_IMPROVEMENT} truncation"
    )

    # 80/20 split (same SEED — deterministic)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(train_ids))
    n_split = int(len(train_ids) * TRAIN_VAL_SPLIT)
    sel_train_ids = [train_ids[i] for i in perm[:n_split]]
    sel_val_ids = [train_ids[i] for i in perm[n_split:]]
    print(f"  train fold: {len(sel_train_ids)}, val fold: {len(sel_val_ids)}")

    # ---- Real-period selection-train data ---------------------------------
    real_train = real[real["UniqueID"].isin(sel_train_ids)].merge(train_df, on="UniqueID")
    real_val = real[real["UniqueID"].isin(sel_val_ids)].merge(train_df, on="UniqueID")
    real_full_train = real[real["UniqueID"].isin(train_ids)].merge(train_df, on="UniqueID")
    real_test = real[real["UniqueID"].isin(test_ids)].set_index("UniqueID").reindex(test_ids).reset_index()

    X_tr = real_train[feature_cols].to_numpy(dtype=np.float64)
    X_va = real_val[feature_cols].to_numpy(dtype=np.float64)
    X_full = real_full_train[feature_cols].to_numpy(dtype=np.float64)
    X_te = real_test[feature_cols].to_numpy(dtype=np.float64)

    y_tr = np.log1p(real_train["next_3m_txn_count"].to_numpy(dtype=np.float64))
    y_va_actual = real_val["next_3m_txn_count"].to_numpy()
    y_full = np.log1p(real_full_train["next_3m_txn_count"].to_numpy(dtype=np.float64))

    # ---- Winsorize using train-fold percentiles --------------------------
    banner("Winsorize features at [0.5%, 99.5%] using train-fold percentiles")
    lo, hi = fit_winsor_bounds(X_tr)
    extreme_features = [
        (feature_cols[i], lo[i], hi[i])
        for i in range(len(feature_cols))
        if abs(hi[i]) > 1e6 or abs(lo[i]) > 1e6
    ]
    print(f"  features with |bounds| > 1e6:")
    for name, l, h in sorted(extreme_features, key=lambda x: -abs(x[2]))[:15]:
        print(f"    {name:40s}  lo={l:.3e}  hi={h:.3e}")

    X_tr = apply_winsor(X_tr, lo, hi)
    X_va = apply_winsor(X_va, lo, hi)
    X_te = apply_winsor(X_te, lo, hi)
    # also winsorize the full-train (using the same bounds; full = sel_train ∪ sel_val)
    lo_full, hi_full = fit_winsor_bounds(X_full)
    X_full = apply_winsor(X_full, lo_full, hi_full)

    # ---- RobustScaler ----------------------------------------------------
    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    # full-train uses its own scaler
    full_scaler = RobustScaler()
    X_full_s = full_scaler.fit_transform(X_full)
    X_te_full_s = full_scaler.transform(X_te)

    # any remaining NaN (RobustScaler can produce inf if IQR=0)
    X_tr_s = np.nan_to_num(X_tr_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_va_s = np.nan_to_num(X_va_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_te_s = np.nan_to_num(X_te_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_full_s = np.nan_to_num(X_full_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_te_full_s = np.nan_to_num(X_te_full_s, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"  X_tr_s after winsor + scale: max={X_tr_s.max():.3e}  min={X_tr_s.min():.3e}")

    # ---- Alpha tuning on selected features (val = held-out 20%) ----------
    banner("Alpha tuning on selected features × winsorized real period")
    alpha_results = []
    for alpha in ALPHA_GRID:
        m = Lasso(alpha=alpha, max_iter=8000, random_state=SEED)
        m.fit(X_tr_s[:, selected_idx], y_tr)
        pred_va_log = np.maximum(m.predict(X_va_s[:, selected_idx]), 0.0)
        pred_va = np.maximum(np.expm1(pred_va_log), 0.0)
        val_rmsle = rmsle(y_va_actual, pred_va)
        n_nz = int((m.coef_ != 0).sum())
        alpha_results.append({"alpha": float(alpha), "val_rmsle": val_rmsle, "n_nonzero": n_nz})
        print(f"  alpha={alpha:.6f}  val_rmsle={val_rmsle:.5f}  nonzero={n_nz}")

    best = min(alpha_results, key=lambda x: x["val_rmsle"])
    print(f"\n  best alpha: {best['alpha']:.6f}, val_rmsle={best['val_rmsle']:.5f}")

    # ---- Refit on full train data ----------------------------------------
    banner("Refit on full train data with best alpha")
    final = Lasso(alpha=best["alpha"], max_iter=10000, random_state=SEED)
    final.fit(X_full_s[:, selected_idx], y_full)
    n_nz_final = int((final.coef_ != 0).sum())
    print(f"  final non-zero coef: {n_nz_final}/{len(selected_idx)}")

    # in-sample train rmsle
    pred_full_log = np.maximum(final.predict(X_full_s[:, selected_idx]), 0.0)
    pred_full = np.maximum(np.expm1(pred_full_log), 0.0)
    in_sample_rmsle = rmsle(real_full_train["next_3m_txn_count"], pred_full)
    print(f"  in-sample train RMSLE: {in_sample_rmsle:.5f}")

    # ---- Test predictions ------------------------------------------------
    pred_te_log = np.maximum(final.predict(X_te_full_s[:, selected_idx]), 0.0)
    # additional safety: clip log predictions at log1p(5000) to prevent extreme blow-ups
    pred_te_log = np.minimum(pred_te_log, np.log1p(5000.0))
    pred_te = np.maximum(np.expm1(pred_te_log), 0.0)
    print(
        f"  test pred stats: min={pred_te.min():.2f} max={pred_te.max():.2f} "
        f"mean={pred_te.mean():.2f} median={np.median(pred_te):.2f}"
    )

    paths = make_submission(test_ids, pred_te, "L1b_lasso_winsor")

    # save artifacts
    summary = {
        "winsor_low": WINSOR_LOW,
        "winsor_high": WINSOR_HIGH,
        "scaler": "RobustScaler",
        "best_alpha": best["alpha"],
        "val_rmsle": best["val_rmsle"],
        "in_sample_train_rmsle": float(in_sample_rmsle),
        "projected_public_lb": float(best["val_rmsle"] + 0.020),
        "n_features": len(selected_features),
        "n_nonzero_final": n_nz_final,
        "alpha_grid": alpha_results,
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "lasso_v2_final.json", "w") as f:
        json.dump(summary, f, indent=2)

    banner("Phase 4 v2 summary")
    print(f"  best alpha           : {best['alpha']:.6f}")
    print(f"  val RMSLE            : {best['val_rmsle']:.5f}")
    print(f"  in-sample train RMSLE: {in_sample_rmsle:.5f}")
    print(f"  projected public LB  : ~{best['val_rmsle'] + 0.020:.4f}")
    print(f"  vs LGBM val 0.38893  : {best['val_rmsle'] - 0.38893:+.5f}")
    print(f"\n  Sam: upload {paths['log1p_zindi'].relative_to(ROOT)} (or wait for ensemble)")


if __name__ == "__main__":
    main()
