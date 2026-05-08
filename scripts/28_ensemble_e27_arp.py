"""Phase 28 — E27-style ensemble using AR(p)-augmented base models.

Target structure (mirrors current best E27 = LB 0.37832):
  E27 = 0.5 * v2_trio + 0.5 * mw_quad
  v2_trio = mean(L7, L8, L10)
  mw_quad = mean(L14, L16, L17, L18)

Three variants emitted:
  E110_partial_arp : only v2 trio swapped to AR(p) versions
  E111_full_arp    : v2 trio AND MW trio swapped (MLP cached)  — LB 0.37797
  E112_full7_arp   : ALL 7 base models swapped (incl. MLP)     — new candidate

Both are mathematically valid 7-model balanced averages with no free
parameters → no overfitting risk (the same structural property that makes
E27 robust). The only change is upstream model content.

Sanity-prints Pearson correlation of each candidate vs E27 so we know if
the AR(p) feature actually shifted the consensus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission  # noqa: E402

SUB = ROOT / "artifacts" / "submissions"
MODELS = ROOT / "artifacts" / "models"


def load_pred(name: str) -> pd.Series:
    df = pd.read_csv(SUB / f"{name}__raw_local.csv")
    df["UniqueID"] = df["UniqueID"].astype(str)
    return df.set_index("UniqueID")["next_3m_txn_count"]


def has_pred(name: str) -> bool:
    return (SUB / f"{name}__raw_local.csv").exists()


def main():
    print("\n" + "=" * 70)
    print("Phase 28 — E27 with AR(p)-augmented base models")
    print("=" * 70)

    # Cached non-arp predictions
    p7  = load_pred("L7_lgbm_v2")
    p8  = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    p18 = load_pred("L18_mlp_mw")
    pE27 = load_pred("E27_balanced_w_mlp")

    # AR(p)-augmented predictions
    p7a  = load_pred("L7arp_lgbm_v2")
    p8a  = load_pred("L8arp_catboost")
    p10a = load_pred("L10arp_xgboost")

    # MW arp versions are optional (only present if 27_mw_trio_arp completed)
    have_mw_arp = (
        has_pred("L14arp_lgbm_mw")
        and has_pred("L16arp_catboost_mw")
        and has_pred("L17arp_xgboost_mw")
    )
    have_mlp_arp = has_pred("L18arp_mlp_mw")
    if have_mw_arp:
        p14a = load_pred("L14arp_lgbm_mw")
        p16a = load_pred("L16arp_catboost_mw")
        p17a = load_pred("L17arp_xgboost_mw")
    if have_mlp_arp:
        p18a = load_pred("L18arp_mlp_mw")
    print(f"  MW arp found: {have_mw_arp}   MLP arp found: {have_mlp_arp}")

    # Align everyone on E27's order
    base_ids = pE27.index.tolist()

    def aligned(s: pd.Series) -> np.ndarray:
        return s.loc[base_ids].to_numpy()

    pE27_arr = aligned(pE27)

    # E27 reproduction sanity (recompute from cached parts; should equal pE27)
    v2_trio_cached = (aligned(p7) + aligned(p8) + aligned(p10)) / 3
    mw_quad_cached = (aligned(p14) + aligned(p16) + aligned(p17) + aligned(p18)) / 4
    e27_recomp = 0.5 * v2_trio_cached + 0.5 * mw_quad_cached
    recomp_diff = float(np.abs(e27_recomp - pE27_arr).max())
    print(f"\n  E27 recomputed-from-parts max abs diff vs cached E27: {recomp_diff:.4f}")
    if recomp_diff > 1.0:
        print("  WARN: large recomputation diff — base components may be misaligned")

    # ---- E110: v2 trio swapped to AR(p), MW unchanged --------------------
    v2_trio_arp = (aligned(p7a) + aligned(p8a) + aligned(p10a)) / 3
    e110 = 0.5 * v2_trio_arp + 0.5 * mw_quad_cached
    candidates = {"E110_partial_arp": e110}

    # ---- E111: full AR(p) GBMs (v2 trio + MW trio), MLP cached ----------
    if have_mw_arp:
        mw_quad_arp = (
            aligned(p14a) + aligned(p16a) + aligned(p17a) + aligned(p18)
        ) / 4  # MLP (p18) cached
        e111 = 0.5 * v2_trio_arp + 0.5 * mw_quad_arp
        candidates["E111_full_arp"] = e111

    # ---- E112: full AR(p) all 7 base models (incl. MLP) ------------------
    if have_mw_arp and have_mlp_arp:
        mw_quad_arp7 = (
            aligned(p14a) + aligned(p16a) + aligned(p17a) + aligned(p18a)
        ) / 4  # MLP swapped to arp version
        e112 = 0.5 * v2_trio_arp + 0.5 * mw_quad_arp7
        candidates["E112_full7_arp"] = e112

    summary: dict = {
        "e27_recomputation_max_diff": recomp_diff,
        "v2_trio_arp_vs_cached": {
            "L7arp_vs_L7":  float(np.corrcoef(aligned(p7a),  aligned(p7))[0, 1]),
            "L8arp_vs_L8":  float(np.corrcoef(aligned(p8a),  aligned(p8))[0, 1]),
            "L10arp_vs_L10": float(np.corrcoef(aligned(p10a), aligned(p10))[0, 1]),
        },
        "candidates": {},
    }
    if have_mw_arp:
        summary["mw_trio_arp_vs_cached"] = {
            "L14arp_vs_L14":  float(np.corrcoef(aligned(p14a),  aligned(p14))[0, 1]),
            "L16arp_vs_L16":  float(np.corrcoef(aligned(p16a),  aligned(p16))[0, 1]),
            "L17arp_vs_L17": float(np.corrcoef(aligned(p17a), aligned(p17))[0, 1]),
        }

    print("\n  Candidate ensembles:")
    for name, arr in candidates.items():
        arr = np.maximum(arr, 0.0)
        paths = make_submission(base_ids, arr, name)
        r = float(np.corrcoef(arr, pE27_arr)[0, 1])
        diff = arr - pE27_arr
        print(f"  {name:25s} r_vs_E27={r:.5f}  mean_diff={diff.mean():+.3f}  "
              f"abs_mean={np.abs(diff).mean():.3f}  max_abs={np.abs(diff).max():.1f}")
        summary["candidates"][name] = {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "corr_vs_E27": r,
            "mean_diff_vs_E27": float(diff.mean()),
            "abs_mean_diff_vs_E27": float(np.abs(diff).mean()),
            "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        }

    with open(MODELS / "ensemble_arp.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("Phase 28 summary")
    print("=" * 70)
    print(f"  E27 LB     : 0.37832")
    print(f"  E111 LB    : 0.37797 (CONFIRMED WIN, +0.00035)")
    print(f"  Buffer to top-25 cutoff (0.379): currently 0.00103")
    print()
    print("  Submission file ready for upload (Zindi):")
    if have_mw_arp and have_mlp_arp:
        print(f"    PRIMARY    artifacts/submissions/E112_full7_arp__log1p_zindi.csv")
        print(f"    (E110/E111 also available but E112 has all 7 base models w/ AR(p))")
    elif have_mw_arp:
        print(f"    PRIMARY    artifacts/submissions/E111_full_arp__log1p_zindi.csv")
    else:
        print(f"    PRIMARY    artifacts/submissions/E110_partial_arp__log1p_zindi.csv")


if __name__ == "__main__":
    main()
