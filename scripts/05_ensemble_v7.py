"""Phase 5 — Ensemble v7: 8-model blends with AR(p) added.

AR(p) correlation profile (Pearson):
  vs L7/L8/L10 (v2 trio)      : 0.89-0.90  — STRONGEST decorrelation in pool
  vs L14/L16/L17 (MW trio)    : 0.93-0.95
  vs MLP                      : 0.938
  vs E27 (current best)       : 0.926

Standalone weak (train RMSLE 0.636), but decorrelation is real. At low weight
(5-12%) the ensemble should benefit from the orthogonal information without
being dragged down by AR(p)'s noise.

Cluster structure for weight design:
  Cluster A (v2):       L7, L8, L10           — 0.997+ internal corr
  Cluster B (MW+MLP):   L14, L16, L17, MLP    — 0.99+ internal corr
  Cluster C (time-series): AR(p)              — 0.89-0.95 vs A and B

Candidates produced (ordered by my confidence in beating E27):
  E30 : 0.475 * v2_trio + 0.475 * mw_quad + 0.05 * ARP   (very low ARP)
  E31 : 0.45  * v2_trio + 0.45  * mw_quad + 0.10 * ARP   (moderate ARP)
  E32 : 0.40  * v2_trio + 0.40  * mw_quad + 0.20 * ARP   (heavy ARP — risk)
  E33 : 0.95  * E27 + 0.05 * ARP                          (E27 + tiny ARP)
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
    print("Phase 5 — Ensemble v7: 8-model blends w/ AR(p)")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    pmlp = load_pred("L18_mlp_mw")
    parp = load_pred("L19_arp")
    pE27 = load_pred("E27_balanced_w_mlp")

    base_ids = p7.index.tolist()

    def to_arr(s):
        return s.loc[base_ids].to_numpy()

    p7, p8, p10, p14, p16, p17, pmlp, parp, pE27 = map(
        to_arr, [p7, p8, p10, p14, p16, p17, pmlp, parp, pE27]
    )

    v2_trio = (p7 + p8 + p10) / 3.0
    mw_quad = (p14 + p16 + p17 + pmlp) / 4.0

    candidates = {
        "E30_arp_5pct": 0.475 * v2_trio + 0.475 * mw_quad + 0.05 * parp,
        "E31_arp_10pct": 0.45 * v2_trio + 0.45 * mw_quad + 0.10 * parp,
        "E32_arp_20pct": 0.40 * v2_trio + 0.40 * mw_quad + 0.20 * parp,
        "E33_e27_plus_arp5pct": 0.95 * pE27 + 0.05 * parp,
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

    with open(MODELS / "ensemble_v7.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("Ensemble v7 — recommended priority")
    print("=" * 70)
    print(f"  E27 (current best)  → LB 0.37832  (in top-25 zone)")
    print()
    print("  PRIORITY (best ensemble bet first):")
    print()
    print("    1. E30_arp_5pct       — minimal ARP weight, safest 0.001-0.002 gain")
    print("    2. E31_arp_10pct      — moderate, larger expected gain w/ slight risk")
    print("    3. E33_e27_plus_arp5pct — equivalent to E30, alternate parameterization")
    print("    4. E32_arp_20pct      — risky, ARP noise may dominate")
    print()
    print("  My pick: E30 first. If it wins → you have buffer in top 25.")
    print("  If E30 ties E27 → try E31 to see if more ARP helps.")


if __name__ == "__main__":
    main()
