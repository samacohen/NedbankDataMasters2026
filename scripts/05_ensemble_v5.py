"""Phase 5 — Ensemble v5: 6-model blends with the multi-window trio.

Diversity profile (Pearson):
  v2 trio internal (L7, L8, L10) : 0.997-0.999  (highly correlated)
  MW trio internal (L14, L16, L17): 0.989-0.997  (highly correlated)
  cross v2 vs MW                 : 0.959-0.988  (DECORRELATED)

L16/L17 vs their v2 counterpart (L8/L10): 0.96-0.97 — MORE decorrelated than
L14 vs L7 (0.983). CatBoost-MW and XGBoost-MW give even better diversity than
LGBM-MW does. E11 worked at 0.3812 with only L14 added; the 6-model ensemble
should improve on that.

Candidates produced:
  E20 : equal 6-way mean (1/6 each)
  E21 : equal 5-way (drop L17 — redundant with L16)
  E22 : v2/MW balanced — equal within each paradigm trio (trio_avg / 2)
  E23 : weighted toward strongest standalones (L7 0.20, L8/L10 0.15, MW trio 0.50/3 each)
  E24 : geometric mean 6-way (log-space averaging, RMSLE-aligned)
  E25 : geometric v2/MW balanced
  E26 : E11-style with L14+L16 averaged in place of L14 alone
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


def main() -> None:
    print("\n" + "=" * 70)
    print("Phase 5 — Ensemble v5: 6-model blends")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")

    # align everything to L7's order
    base_ids = p7.index.tolist()
    p7 = p7.loc[base_ids].to_numpy()
    p8 = p8.loc[base_ids].to_numpy()
    p10 = p10.loc[base_ids].to_numpy()
    p14 = p14.loc[base_ids].to_numpy()
    p16 = p16.loc[base_ids].to_numpy()
    p17 = p17.loc[base_ids].to_numpy()

    print(f"\n  6 model means: L7={p7.mean():.2f} L8={p8.mean():.2f} L10={p10.mean():.2f} "
          f"L14={p14.mean():.2f} L16={p16.mean():.2f} L17={p17.mean():.2f}")

    def gmean(*arrs_w):
        log_terms = [w * np.log1p(np.maximum(a, 0.0)) for a, w in arrs_w]
        return np.maximum(np.expm1(np.sum(log_terms, axis=0)), 0.0)

    # v2 and MW trio averages (used as building blocks)
    v2_trio = (p7 + p8 + p10) / 3.0
    mw_trio = (p14 + p16 + p17) / 3.0

    candidates = {
        # arithmetic blends
        "E20_avg_6way": (p7 + p8 + p10 + p14 + p16 + p17) / 6.0,
        "E21_avg_5way": (p7 + p8 + p10 + p14 + p16) / 5.0,
        "E22_v2_mw_balanced": 0.5 * v2_trio + 0.5 * mw_trio,
        "E23_weighted_strong": 0.20 * p7 + 0.15 * p8 + 0.15 * p10 + 0.17 * p14 + 0.17 * p16 + 0.16 * p17,
        # geometric blends (RMSLE-aligned)
        "E24_geo_6way": gmean(*[(p, 1/6) for p in (p7, p8, p10, p14, p16, p17)]),
        "E25_geo_v2_mw_balanced": gmean((v2_trio, 0.5), (mw_trio, 0.5)),
        # E11-style but with averaged MW pair
        "E26_e11_w_l14_l16_avg": (
            0.30 * p7 + 0.25 * p8 + 0.25 * p10 + 0.20 * ((p14 + p16) / 2.0)
        ),
    }

    summary = {}
    for name, pred in candidates.items():
        pred = np.maximum(pred, 0.0)
        paths = make_submission(base_ids, pred, name)
        summary[name] = {
            "mean": float(pred.mean()),
            "median": float(np.median(pred)),
            "min": float(pred.min()),
            "max": float(pred.max()),
            "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        }

    with open(MODELS / "ensemble_v5.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("Ensemble v5 — recommended upload priority")
    print("=" * 70)
    print(f"  current best : E11 (4-way w/ L14)          → LB 0.3812")
    print()
    print("  PRIORITY ORDER (best ensemble bet first):")
    print()
    print("  TIER 1 — most likely big wins:")
    print("    1. E22_v2_mw_balanced   — equal v2/MW paradigm split, simple, theoretically optimal")
    print("    2. E25_geo_v2_mw_balanced — same as E22 but log-space (metric-aligned)")
    print()
    print("  TIER 2 — broader 6-way blends:")
    print("    3. E20_avg_6way         — equal 6-way mean (simplest)")
    print("    4. E24_geo_6way         — log-space 6-way")
    print()
    print("  TIER 3 — refinements:")
    print("    5. E26_e11_w_l14_l16_avg — E11 recipe but with MW pair averaged in")
    print("    6. E23_weighted_strong   — favors L7 slightly, balanced MW")
    print()
    print("  Sam: upload E22 first if quota allows. If E22 wins, try E25 next.")


if __name__ == "__main__":
    main()
