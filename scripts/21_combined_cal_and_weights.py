"""Phase 21 — Combine isotonic calibration + weight optimization.

REASONING
---------
Phase 19 (calibration alone): +0.00487 OOF (E27)
Phase 20 (weight opt alone): +0.00186 OOF
Combined should give >0.005 OOF improvement.

PROCEDURE
---------
1. Fit isotonic per model in log space (using OOF preds + actual targets)
2. Apply each model's isotonic to its OOF preds → calibrated OOF
3. Optimize weights on the CALIBRATED OOF preds (linear-space RMSLE)
4. Apply each model's isotonic to its TEST preds → calibrated test preds
5. Blend calibrated test preds with optimal weights → final prediction

Outputs
-------
    artifacts/submissions/E90_cal_plus_weights__*.csv
    artifacts/submissions/E91_cal_eq_weights__*.csv  (calibrated, equal weights — sanity)
    artifacts/models/cal_plus_weights.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_MODELS = ROOT / "artifacts" / "models"
SUB = ROOT / "artifacts" / "submissions"
MODEL_NAMES = ["L7", "L8", "L10", "L14", "L16", "L17", "L18"]
OOF_COLS = ["oof_l7", "oof_l8", "oof_l10", "oof_l14", "oof_l16", "oof_l17", "oof_l18"]
TEST_FILES = ["L7_lgbm_v2", "L8_catboost", "L10_xgboost",
              "L14_lgbm_mw", "L16_catboost_mw", "L17_xgboost_mw", "L18_mlp_mw"]


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


def fit_log_iso(y_pred, y_actual):
    iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
    iso.fit(np.log1p(np.maximum(y_pred, 0.0)), np.log1p(np.maximum(y_actual, 0.0)))

    def transform(x):
        log_x = np.log1p(np.maximum(np.asarray(x, dtype=np.float64), 0.0))
        return np.maximum(np.expm1(iso.predict(log_x)), 0.0)

    return transform


def linear_obj(weights, preds_matrix, actual):
    blend = preds_matrix @ weights
    blend = np.maximum(blend, 0.0)
    return rmsle(actual, blend)


def opt_weights(preds_matrix, actual, n_models):
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n_models

    starts = [np.ones(n_models) / n_models]
    for i in range(n_models):
        w = np.ones(n_models) * 0.05
        w[i] = 1.0 - 0.05 * (n_models - 1)
        starts.append(w)
    starts.append(np.array([0.167, 0.167, 0.167, 0.125, 0.125, 0.125, 0.125]))

    best_w, best_loss = None, np.inf
    for w0 in starts:
        try:
            res = minimize(
                lambda w: linear_obj(w, preds_matrix, actual),
                w0, method="SLSQP",
                constraints=constraints, bounds=bounds,
                options={"ftol": 1e-7, "maxiter": 500},
            )
            if res.fun < best_loss:
                best_loss = res.fun
                best_w = res.x
        except Exception as e:
            print(f"    start failed: {e}", flush=True)
    return best_w, best_loss


def main():
    banner("Phase 21 — Combined calibration + weight optimization")

    oof = pd.read_parquet(OUT_MODELS / "oof_preds.parquet")
    full = oof[OOF_COLS].notna().all(axis=1).to_numpy()
    sub = oof.loc[full].reset_index(drop=True)
    actual = sub["actual_target"].to_numpy()
    raw_oof = sub[OOF_COLS].to_numpy()
    print(f"  full OOF customers: {len(sub)}", flush=True)

    # ---- Step 1: Per-model isotonic ----
    banner("Step 1 — Fit per-model isotonic (log space)")
    isotonics = {}
    cal_oof = np.zeros_like(raw_oof)
    for i, name in enumerate(MODEL_NAMES):
        iso = fit_log_iso(raw_oof[:, i], actual)
        isotonics[name] = iso
        cal_oof[:, i] = iso(raw_oof[:, i])
        raw_r = rmsle(actual, raw_oof[:, i])
        cal_r = rmsle(actual, cal_oof[:, i])
        print(f"  {name:5s}: raw={raw_r:.5f}  cal={cal_r:.5f}  Δ {raw_r - cal_r:+.5f}", flush=True)

    # ---- Step 2: Sanity baselines on calibrated OOF ----
    banner("Step 2 — Calibrated baselines (sanity)")
    e27_w = np.array([1/6, 1/6, 1/6, 1/8, 1/8, 1/8, 1/8])
    e27_w /= e27_w.sum()
    cal_e27_rmsle = linear_obj(e27_w, cal_oof, actual)
    print(f"  E27 weights on cal-OOF: {cal_e27_rmsle:.5f}", flush=True)

    eq_w = np.ones(7) / 7
    cal_eq_rmsle = linear_obj(eq_w, cal_oof, actual)
    print(f"  Equal weights on cal-OOF: {cal_eq_rmsle:.5f}", flush=True)

    # ---- Step 3: Optimize weights on calibrated OOF ----
    banner("Step 3 — Weight optimization on CALIBRATED OOF")
    w_opt, loss_opt = opt_weights(cal_oof, actual, 7)
    print(f"  optimal weights: {dict(zip(MODEL_NAMES, w_opt.round(4)))}", flush=True)
    print(f"  optimal cal-OOF RMSLE: {loss_opt:.5f}", flush=True)

    # ---- Step 4: Apply to test ----
    banner("Step 4 — Apply calibration + weights to test")

    def load_test(name):
        d = pd.read_csv(SUB / f"{name}__raw_local.csv")
        d["UniqueID"] = d["UniqueID"].astype(str)
        return d

    e27_test = load_test("E27_balanced_w_mlp")
    test_ids = e27_test["UniqueID"].tolist()

    test_raw = []
    for m in TEST_FILES:
        p = load_test(m).set_index("UniqueID").loc[test_ids, "next_3m_txn_count"].to_numpy()
        test_raw.append(p)
    test_raw = np.column_stack(test_raw)  # (3584, 7)

    # Apply each model's calibration to its test preds
    test_cal = np.zeros_like(test_raw)
    for i, name in enumerate(MODEL_NAMES):
        test_cal[:, i] = isotonics[name](test_raw[:, i])

    # Final ensembles
    e90 = np.maximum(test_cal @ w_opt, 0.0)
    e91 = np.maximum(test_cal @ eq_w, 0.0)
    e92 = np.maximum(test_cal @ e27_w, 0.0)  # cal + E27 weights

    # also try LOG-space blend with optimal weights (might be a hair better)
    log_test_cal = np.log1p(test_cal)
    log_w_opt, loss_log = opt_weights(np.log1p(cal_oof), np.log1p(actual), 7)
    print(f"\n  log-space optimal weights: {dict(zip(MODEL_NAMES, log_w_opt.round(4)))}", flush=True)
    e93 = np.maximum(np.expm1(log_test_cal @ log_w_opt), 0.0)

    print(f"\n  E90 cal+optweights: min={e90.min():.2f} max={e90.max():.2f} mean={e90.mean():.2f}", flush=True)
    print(f"  E91 cal+equal     : min={e91.min():.2f} max={e91.max():.2f} mean={e91.mean():.2f}", flush=True)
    print(f"  E92 cal+E27 wts   : min={e92.min():.2f} max={e92.max():.2f} mean={e92.mean():.2f}", flush=True)
    print(f"  E93 log+optweights: min={e93.min():.2f} max={e93.max():.2f} mean={e93.mean():.2f}", flush=True)

    paths_90 = make_submission(test_ids, e90, "E90_cal_plus_optweights")
    paths_91 = make_submission(test_ids, e91, "E91_cal_plus_eq")
    paths_92 = make_submission(test_ids, e92, "E92_cal_plus_e27wts")
    paths_93 = make_submission(test_ids, e93, "E93_logblend_cal")

    summary = {
        "raw_oof_e27": 0.37308,
        "cal_oof_e27_weights": float(cal_e27_rmsle),
        "cal_oof_equal_weights": float(cal_eq_rmsle),
        "cal_oof_optimal_weights": float(loss_opt),
        "logspace_optimal": float(loss_log),
        "improvement_e27_vs_baseline": 0.37308 - float(cal_e27_rmsle),
        "improvement_optimal_vs_e27_baseline": 0.37308 - float(loss_opt),
        "optimal_weights": {n: float(w) for n, w in zip(MODEL_NAMES, w_opt)},
        "logspace_optimal_weights": {n: float(w) for n, w in zip(MODEL_NAMES, log_w_opt)},
        "submissions": {
            "E90_cal_plus_optweights": str(paths_90["log1p_zindi"].relative_to(ROOT)),
            "E91_cal_plus_eq": str(paths_91["log1p_zindi"].relative_to(ROOT)),
            "E92_cal_plus_e27wts": str(paths_92["log1p_zindi"].relative_to(ROOT)),
            "E93_logblend_cal": str(paths_93["log1p_zindi"].relative_to(ROOT)),
        },
    }
    with open(OUT_MODELS / "cal_plus_weights.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 21 summary")
    print(f"  raw E27 OOF RMSLE        : 0.37308 (LB 0.37832)", flush=True)
    print(f"  cal+E27wts OOF RMSLE     : {cal_e27_rmsle:.5f}  (Δ {0.37308 - cal_e27_rmsle:+.5f})", flush=True)
    print(f"  cal+equal OOF RMSLE      : {cal_eq_rmsle:.5f}  (Δ {0.37308 - cal_eq_rmsle:+.5f})", flush=True)
    print(f"  cal+optimal OOF RMSLE    : {loss_opt:.5f}  (Δ {0.37308 - loss_opt:+.5f})", flush=True)
    print(f"  logspace+optimal         : {loss_log:.5f}  (Δ {0.37308 - loss_log:+.5f})", flush=True)
    print(f"\n  OOF→LB gap is roughly +0.005 (OOF was 0.005 optimistic).", flush=True)
    print(f"  So OOF improvement of X likely → LB improvement of ~X/2.", flush=True)
    print(f"  Best bets: E90 (cal+optweights), E92 (cal+E27wts) — submit both, see.", flush=True)


if __name__ == "__main__":
    main()
