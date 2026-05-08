"""Phase 5 — Ensemble v8b: L21 in v2 cluster (correcting E38's mistake).

E38 put L21 (which is 0.99 corr with v2 trio, only 0.97 with MW trio) into
the MW cluster. Wrong place. This script rebuilds with L21 properly placed
in the v2 cluster.

Candidates:
  E40 : 0.5 * (L7+L8+L10+L21)/4 + 0.5 * (L14+L16+L17+MLP)/4
        — L21 added to v2 cluster (instead of MW). Structurally clean.
  E41 : 0.5 * (L7+L8+L10+L21)/4 + 0.5 * (L14+L16+L17+MLP+ARP)/5
        — also bring back AR(p) at low cluster weight (1/10 = 0.10), since
          ARP's 0.89 v2 corr is uniquely orthogonal even if standalone weak.
          Hedged via the 4-model MW cluster averaging.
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


def load_pred(name):
    df = pd.read_csv(SUB / f"{name}__raw_local.csv")
    df["UniqueID"] = df["UniqueID"].astype(str)
    return df.set_index("UniqueID")["next_3m_txn_count"]


def main():
    print("\n" + "=" * 70)
    print("Phase 5 — Ensemble v8b: L21 placed correctly (in v2 cluster)")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    pmlp = load_pred("L18_mlp_mw")
    pet = load_pred("L21_extratrees")
    parp = load_pred("L19_arp")

    base_ids = p7.index.tolist()

    def to_arr(s): return s.loc[base_ids].to_numpy()
    p7, p8, p10, p14, p16, p17, pmlp, pet, parp = map(
        to_arr, [p7, p8, p10, p14, p16, p17, pmlp, pet, parp]
    )

    v2_quad = (p7 + p8 + p10 + pet) / 4.0           # v2 cluster + L21 (ET)
    mw_quad = (p14 + p16 + p17 + pmlp) / 4.0        # MW cluster (E27 structure)
    mw_pent = (p14 + p16 + p17 + pmlp + parp) / 5.0 # MW cluster + ARP

    candidates = {
        "E40_l21_in_v2_cluster": 0.5 * v2_quad + 0.5 * mw_quad,
        "E41_l21_in_v2_arp_in_mw": 0.5 * v2_quad + 0.5 * mw_pent,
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

    with open(MODELS / "ensemble_v8b.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("v8b summary — L21 placement experiment")
    print("=" * 70)
    print("  E27 (current best)      → LB 0.37832")
    print("  E38 (L21 in MW cluster) → LB 0.37934 (LOST — wrong placement)")
    print()
    print("  Candidates:")
    print("    E40 — L21 in v2 cluster (clean structural fix)")
    print("    E41 — E40 + AR(p) in MW cluster (hedged comeback for ARP)")
    print()
    print("  My pick: E40 first — cleaner experiment.")
    print("  If E40 wins → know L21 helps (just in right cluster).")
    print("  If E40 ties E27 → L21 doesn't add diversity, drop it.")


if __name__ == "__main__":
    main()
