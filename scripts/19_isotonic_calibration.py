"""Phase 19 — Isotonic calibration of E27 using OOF predictions.

REASONING
---------
RMSLE is calibration-sensitive: if predicted-vs-actual diverges systematically
at any prediction range, the metric punishes us. We've never explicitly
calibrated. E27's pred mean (139.32) sits below target mean (~145), and the
high tail (max 1723) is suspicious vs target max.

Isotonic regression learns a monotone-non-decreasing map from predictions to
actuals. It can shift the high tail down, the low tail up, or vice versa —
whatever the data demands. Critically: it preserves the rank order of
predictions (so customers ranked highest stay ranked highest).

PROCEDURE
---------
1. Build E27 OOF: 0.5 * (L7+L8+L10)/3 + 0.5 * (L14+L16+L17+L18)/4 from 18_proper_oof.py
2. Fit isotonic on (E27_oof, actual_target)
3. Compute calibrated_E27_oof RMSLE — should improve over raw E27_oof
4. Apply isotonic to existing test predictions of E27 → E70 submission

DIAGNOSTIC SUBMISSIONS
----------------------
E70 — calibrated E27. The headline.
E71 — calibrated v2_trio + 0.5 raw_mw_quad (sanity: maybe only v2 needs cal)
E72 — raw v2_trio + 0.5 calibrated_mw_quad (sanity flip)

Outputs:
    artifacts/submissions/E70_isotonic_e27__*.csv
    artifacts/submissions/E71_isotonic_v2only__*.csv
    artifacts/submissions/E72_isotonic_mwonly__*.csv
    artifacts/models/isotonic_calibration.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_MODELS = ROOT / "artifacts" / "models"
SUB = ROOT / "artifacts" / "submissions"


def banner(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)


def fit_iso_log(y_pred, y_actual):
    """Fit isotonic in LOG space. RMSLE measures error in log1p space, so
    isotonic on raw counts (Jensen-biased high) is wrong; isotonic on log1p
    targets the right conditional quantile.

    Wrapper: maps raw pred → log1p → isotonic → expm1.
    """
    iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
    iso.fit(np.log1p(np.maximum(y_pred, 0.0)), np.log1p(np.maximum(y_actual, 0.0)))

    class LogSpaceIso:
        def __init__(self, iso):
            self.iso = iso
        def predict(self, x):
            x = np.asarray(x, dtype=np.float64)
            log_x = np.log1p(np.maximum(x, 0.0))
            log_out = self.iso.predict(log_x)
            return np.maximum(np.expm1(log_out), 0.0)

    return LogSpaceIso(iso)


# Keep the old name pointing to the new function
fit_iso = fit_iso_log


def main():
    banner("Phase 19 — Isotonic calibration of E27")

    # ---- Load OOF predictions ----
    oof_path = OUT_MODELS / "oof_preds.parquet"
    if not oof_path.exists():
        print(f"  ERROR: {oof_path} not found. Run scripts/18_proper_oof.py first.")
        sys.exit(1)
    oof = pd.read_parquet(oof_path)
    print(f"  loaded OOF: shape={oof.shape}", flush=True)

    pred_cols = ["oof_l7", "oof_l8", "oof_l10", "oof_l14", "oof_l16", "oof_l17", "oof_l18"]
    full = oof[pred_cols].notna().all(axis=1).to_numpy()
    print(f"  customers with full 7-model OOF: {full.sum()} / {len(oof)}", flush=True)

    sub_oof = oof.loc[full].reset_index(drop=True)
    actual_oof = sub_oof["actual_target"].to_numpy()

    # ---- Build E27 OOF ----
    v2_trio_oof = (sub_oof["oof_l7"].to_numpy() + sub_oof["oof_l8"].to_numpy()
                   + sub_oof["oof_l10"].to_numpy()) / 3.0
    mw_quad_oof = (sub_oof["oof_l14"].to_numpy() + sub_oof["oof_l16"].to_numpy()
                   + sub_oof["oof_l17"].to_numpy() + sub_oof["oof_l18"].to_numpy()) / 4.0
    e27_oof = 0.5 * v2_trio_oof + 0.5 * mw_quad_oof

    raw_rmsle = rmsle(actual_oof, e27_oof)
    print(f"\n  E27 raw OOF RMSLE     : {raw_rmsle:.5f}", flush=True)

    # ---- Fit isotonic on E27 OOF ----
    banner("Fitting isotonic regression")
    iso_e27 = fit_iso(e27_oof, actual_oof)
    e27_oof_cal = iso_e27.predict(e27_oof)
    cal_rmsle = rmsle(actual_oof, e27_oof_cal)
    print(f"  E27 calibrated OOF RMSLE: {cal_rmsle:.5f}", flush=True)
    print(f"  improvement            : {raw_rmsle - cal_rmsle:+.5f}", flush=True)

    # also fit per-cluster
    iso_v2 = fit_iso(v2_trio_oof, actual_oof)
    iso_mw = fit_iso(mw_quad_oof, actual_oof)
    v2_cal = iso_v2.predict(v2_trio_oof)
    mw_cal = iso_mw.predict(mw_quad_oof)
    e27_oof_per_cluster = 0.5 * v2_cal + 0.5 * mw_cal
    cal_pc_rmsle = rmsle(actual_oof, e27_oof_per_cluster)
    print(f"  E27 per-cluster cal OOF: {cal_pc_rmsle:.5f}", flush=True)
    print(f"  per-cluster improvement: {raw_rmsle - cal_pc_rmsle:+.5f}", flush=True)

    # ---- Diagnose the calibration map ----
    banner("Calibration map sample (E27 raw → calibrated)")
    sample_pts = [10, 50, 100, 150, 200, 300, 500, 800]
    for x in sample_pts:
        y = float(iso_e27.predict([x])[0])
        ratio = y / x if x > 0 else 0
        print(f"    pred={x:5d}  → cal={y:7.2f}  (×{ratio:.3f})", flush=True)

    # ---- Apply to test predictions ----
    banner("Applying calibration to test predictions")

    def load_test(name):
        d = pd.read_csv(SUB / f"{name}__raw_local.csv")
        d["UniqueID"] = d["UniqueID"].astype(str)
        return d

    e27_test = load_test("E27_balanced_w_mlp")
    test_ids = e27_test["UniqueID"].tolist()
    e27_test_raw = e27_test["next_3m_txn_count"].to_numpy()

    e27_test_cal = iso_e27.predict(e27_test_raw)
    e27_test_cal = np.maximum(e27_test_cal, 0.0)

    print(f"  E27 raw test:  min={e27_test_raw.min():.2f} max={e27_test_raw.max():.2f} mean={e27_test_raw.mean():.2f}", flush=True)
    print(f"  E27 cal test:  min={e27_test_cal.min():.2f} max={e27_test_cal.max():.2f} mean={e27_test_cal.mean():.2f}", flush=True)

    paths_70 = make_submission(test_ids, e27_test_cal, "E70_isotonic_e27")

    # E71: calibrate v2 only
    l7_test = load_test("L7_lgbm_v2")["next_3m_txn_count"].to_numpy()
    l8_test = load_test("L8_catboost")["next_3m_txn_count"].to_numpy()
    l10_test = load_test("L10_xgboost")["next_3m_txn_count"].to_numpy()
    l14_test = load_test("L14_lgbm_mw")["next_3m_txn_count"].to_numpy()
    l16_test = load_test("L16_catboost_mw")["next_3m_txn_count"].to_numpy()
    l17_test = load_test("L17_xgboost_mw")["next_3m_txn_count"].to_numpy()
    l18_test = load_test("L18_mlp_mw")["next_3m_txn_count"].to_numpy()

    v2_trio_test = (l7_test + l8_test + l10_test) / 3.0
    mw_quad_test = (l14_test + l16_test + l17_test + l18_test) / 4.0
    v2_trio_test_cal = np.maximum(iso_v2.predict(v2_trio_test), 0.0)
    mw_quad_test_cal = np.maximum(iso_mw.predict(mw_quad_test), 0.0)
    e71 = np.maximum(0.5 * v2_trio_test_cal + 0.5 * mw_quad_test, 0.0)
    e72 = np.maximum(0.5 * v2_trio_test + 0.5 * mw_quad_test_cal, 0.0)
    e_per_cluster = np.maximum(0.5 * v2_trio_test_cal + 0.5 * mw_quad_test_cal, 0.0)

    paths_71 = make_submission(test_ids, e71, "E71_isotonic_v2only")
    paths_72 = make_submission(test_ids, e72, "E72_isotonic_mwonly")
    paths_per_cluster = make_submission(test_ids, e_per_cluster, "E73_isotonic_per_cluster")

    summary = {
        "raw_oof_rmsle": float(raw_rmsle),
        "calibrated_oof_rmsle_e27_only": float(cal_rmsle),
        "calibrated_oof_rmsle_per_cluster": float(cal_pc_rmsle),
        "expected_improvement_e27": float(raw_rmsle - cal_rmsle),
        "expected_improvement_per_cluster": float(raw_rmsle - cal_pc_rmsle),
        "calibration_map_sample": {str(x): float(iso_e27.predict([x])[0]) for x in sample_pts},
        "submissions": {
            "E70_isotonic_e27": str(paths_70["log1p_zindi"].relative_to(ROOT)),
            "E71_isotonic_v2only": str(paths_71["log1p_zindi"].relative_to(ROOT)),
            "E72_isotonic_mwonly": str(paths_72["log1p_zindi"].relative_to(ROOT)),
            "E73_isotonic_per_cluster": str(paths_per_cluster["log1p_zindi"].relative_to(ROOT)),
        },
    }
    with open(OUT_MODELS / "isotonic_calibration.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 19 summary")
    print(f"  raw E27 OOF rmsle   : {raw_rmsle:.5f}", flush=True)
    print(f"  cal E27 OOF rmsle   : {cal_rmsle:.5f}  (Δ {raw_rmsle - cal_rmsle:+.5f})", flush=True)
    print(f"  cal per-cluster OOF : {cal_pc_rmsle:.5f}  (Δ {raw_rmsle - cal_pc_rmsle:+.5f})", flush=True)
    print(f"  E27 actual LB       : 0.37832", flush=True)
    print(f"\n  Recommended priority:", flush=True)
    print(f"    1. E70_isotonic_e27       (single ensemble cal, simplest)", flush=True)
    print(f"    2. E73_isotonic_per_cluster (calibrate v2 + MW separately, then blend)", flush=True)


if __name__ == "__main__":
    main()
