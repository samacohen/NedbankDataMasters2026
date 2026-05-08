"""Phase 20 — Optimize ensemble weights via constrained optimization on OOF.

REASONING
---------
E27's weights (0.5/0.5 v2/MW) and E22's (1/6 each) were chosen by intuition,
not optimization. With proper OOF predictions in hand, we can fit the
optimal weights directly:
    minimize RMSLE( weighted_combo(L7..L18, w), actual )
    subject to:  w_i >= 0,  sum(w_i) = 1

Use scipy.optimize.minimize with SLSQP (handles equality + inequality).
Multi-start to avoid local optima.

We also try LOG-space weight optimization: optimize weights on log1p
predictions, then convert back. Closer to the metric.

OUTPUTS
-------
    artifacts/submissions/E80_weighted_optimal__*.csv     (linear-space weights)
    artifacts/submissions/E81_weighted_optimal_log__*.csv (log-space weights)
    artifacts/models/weight_optimization.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_MODELS = ROOT / "artifacts" / "models"
SUB = ROOT / "artifacts" / "submissions"
MODEL_NAMES = ["L7", "L8", "L10", "L14", "L16", "L17", "L18"]
OOF_COLS = ["oof_l7", "oof_l8", "oof_l10", "oof_l14", "oof_l16", "oof_l17", "oof_l18"]


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


def linear_obj(weights, preds_matrix, actual):
    """RMSLE of weighted linear combination."""
    blend = preds_matrix @ weights
    blend = np.maximum(blend, 0.0)
    return rmsle(actual, blend)


def log_obj(weights, log_preds_matrix, actual):
    """RMSLE where the blend happens in log1p space."""
    log_blend = log_preds_matrix @ weights
    blend = np.maximum(np.expm1(log_blend), 0.0)
    return rmsle(actual, blend)


def optimize_weights(preds_matrix, actual, n_models, log_space=False):
    """SLSQP-constrained weight optimization. Multi-start.
    Returns best (weights, oof_rmsle)."""
    if log_space:
        log_preds = np.log1p(np.maximum(preds_matrix, 0.0))
        obj = lambda w: log_obj(w, log_preds, actual)
    else:
        obj = lambda w: linear_obj(w, preds_matrix, actual)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n_models

    best_w, best_loss = None, np.inf

    # multi-start: equal weights, edge cases (all on one model)
    starts = [np.ones(n_models) / n_models]
    for i in range(n_models):
        w = np.ones(n_models) * 0.05
        w[i] = 1.0 - 0.05 * (n_models - 1)
        starts.append(w)
    # also an E27-like start (heavier on first 3, lighter on last 4)
    starts.append(np.array([0.167, 0.167, 0.167, 0.125, 0.125, 0.125, 0.125]))

    for w0 in starts:
        try:
            res = minimize(
                obj, w0, method="SLSQP",
                constraints=constraints, bounds=bounds,
                options={"ftol": 1e-7, "maxiter": 500},
            )
            if res.fun < best_loss:
                best_loss = res.fun
                best_w = res.x
        except Exception as e:
            print(f"    start {w0[:3]}... failed: {e}", flush=True)

    return best_w, best_loss


def main():
    banner("Phase 20 — Optimize ensemble weights on OOF")

    # ---- Load OOF ----
    oof_path = OUT_MODELS / "oof_preds.parquet"
    if not oof_path.exists():
        print(f"  ERROR: {oof_path} not found.")
        sys.exit(1)
    oof = pd.read_parquet(oof_path)
    full = oof[OOF_COLS].notna().all(axis=1).to_numpy()
    sub = oof.loc[full].reset_index(drop=True)
    actual = sub["actual_target"].to_numpy()
    preds_matrix = sub[OOF_COLS].to_numpy()  # (n, 7)
    print(f"  full OOF customers: {len(sub)}", flush=True)
    print(f"  preds_matrix shape: {preds_matrix.shape}", flush=True)

    # baseline: E27 weights
    e27_weights = np.array([1/6, 1/6, 1/6, 1/8, 1/8, 1/8, 1/8])
    e27_weights /= e27_weights.sum()  # normalize to sum=1
    e27_oof_rmsle = linear_obj(e27_weights, preds_matrix, actual)
    print(f"\n  E27 baseline weights: {e27_weights.round(4)}", flush=True)
    print(f"  E27 OOF RMSLE        : {e27_oof_rmsle:.5f}", flush=True)

    # equal weights baseline
    eq_weights = np.ones(7) / 7
    eq_oof_rmsle = linear_obj(eq_weights, preds_matrix, actual)
    print(f"  Equal weights (1/7)  : {eq_oof_rmsle:.5f}", flush=True)

    # ---- Optimize: linear space ----
    banner("Optimization 1 — linear-space weights (minimize RMSLE)")
    w_lin, loss_lin = optimize_weights(preds_matrix, actual, 7, log_space=False)
    print(f"  optimal weights: {dict(zip(MODEL_NAMES, w_lin.round(4)))}", flush=True)
    print(f"  optimal OOF RMSLE: {loss_lin:.5f}", flush=True)
    print(f"  improvement vs E27: {e27_oof_rmsle - loss_lin:+.5f}", flush=True)

    # ---- Optimize: log space ----
    banner("Optimization 2 — log-space weights (geometric blend)")
    w_log, loss_log = optimize_weights(preds_matrix, actual, 7, log_space=True)
    print(f"  optimal log weights: {dict(zip(MODEL_NAMES, w_log.round(4)))}", flush=True)
    print(f"  log-blend OOF RMSLE: {loss_log:.5f}", flush=True)
    print(f"  improvement vs E27: {e27_oof_rmsle - loss_log:+.5f}", flush=True)

    # ---- Apply to test ----
    banner("Applying optimal weights to test")

    def load_test(name):
        d = pd.read_csv(SUB / f"{name}__raw_local.csv")
        d["UniqueID"] = d["UniqueID"].astype(str)
        return d

    test_models = ["L7_lgbm_v2", "L8_catboost", "L10_xgboost",
                   "L14_lgbm_mw", "L16_catboost_mw", "L17_xgboost_mw", "L18_mlp_mw"]
    e27_test = load_test("E27_balanced_w_mlp")
    test_ids = e27_test["UniqueID"].tolist()

    test_preds = []
    for m in test_models:
        p = load_test(m).set_index("UniqueID").loc[test_ids, "next_3m_txn_count"].to_numpy()
        test_preds.append(p)
    test_preds = np.column_stack(test_preds)

    e80 = np.maximum(test_preds @ w_lin, 0.0)
    log_test = np.log1p(np.maximum(test_preds, 0.0))
    e81 = np.maximum(np.expm1(log_test @ w_log), 0.0)

    print(f"  E80 (linear opt) test: min={e80.min():.2f} max={e80.max():.2f} mean={e80.mean():.2f}", flush=True)
    print(f"  E81 (log opt)    test: min={e81.min():.2f} max={e81.max():.2f} mean={e81.mean():.2f}", flush=True)

    paths_80 = make_submission(test_ids, e80, "E80_weighted_optimal")
    paths_81 = make_submission(test_ids, e81, "E81_weighted_optimal_log")

    summary = {
        "e27_baseline_oof_rmsle": float(e27_oof_rmsle),
        "equal_weights_oof_rmsle": float(eq_oof_rmsle),
        "optimal_linear_oof_rmsle": float(loss_lin),
        "optimal_log_oof_rmsle": float(loss_log),
        "optimal_linear_weights": {n: float(w) for n, w in zip(MODEL_NAMES, w_lin)},
        "optimal_log_weights": {n: float(w) for n, w in zip(MODEL_NAMES, w_log)},
        "expected_improvement_linear": float(e27_oof_rmsle - loss_lin),
        "expected_improvement_log": float(e27_oof_rmsle - loss_log),
    }
    with open(OUT_MODELS / "weight_optimization.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 20 summary")
    print(f"  E27 baseline OOF RMSLE : {e27_oof_rmsle:.5f}", flush=True)
    print(f"  optimal linear         : {loss_lin:.5f}  (Δ {e27_oof_rmsle - loss_lin:+.5f})", flush=True)
    print(f"  optimal log            : {loss_log:.5f}  (Δ {e27_oof_rmsle - loss_log:+.5f})", flush=True)
    print(f"  E27 actual LB          : 0.37832", flush=True)


if __name__ == "__main__":
    main()
