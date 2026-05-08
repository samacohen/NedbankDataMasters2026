"""Phase 5 — Ensemble v8: E27 + L21 ExtraTrees variants.

L21 (ExtraTrees on MW stack) correlations:
  vs E27 (current best)       : 0.9928   (similar to MLP's 0.993)
  vs v2 trio                  : 0.992-0.994
  vs MW trio (L14/16/17)      : 0.967-0.991
  vs MLP                      : 0.9813

Standalone bagged val 0.353 (similar to MLP's 0.346). Modest decorrelation
from L16/L17 specifically (0.967). Expected lift via ensemble: +0.001-0.002.

Candidates:
  E36 : 0.95 * E27 + 0.05 * L21       (tiny ET weight, safe)
  E37 : 0.90 * E27 + 0.10 * L21       (modest ET weight)
  E38 : 8-model balanced — 0.5 * v2_trio + 0.5 * pent (L14,L16,L17,MLP,L21)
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
    print("Phase 5 — Ensemble v8: E27 + L21 (ExtraTrees) variants")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    pmlp = load_pred("L18_mlp_mw")
    pet = load_pred("L21_extratrees")
    pE27 = load_pred("E27_balanced_w_mlp")

    base_ids = p7.index.tolist()
    arrs = {
        n: s.loc[base_ids].to_numpy()
        for n, s in [("p7",p7),("p8",p8),("p10",p10),("p14",p14),
                     ("p16",p16),("p17",p17),("pmlp",pmlp),("pet",pet),("pE27",pE27)]
    }

    v2_trio = (arrs["p7"] + arrs["p8"] + arrs["p10"]) / 3.0
    mw_pent = (arrs["p14"] + arrs["p16"] + arrs["p17"] + arrs["pmlp"] + arrs["pet"]) / 5.0

    candidates = {
        "E36_e27_plus_et5": 0.95 * arrs["pE27"] + 0.05 * arrs["pet"],
        "E37_e27_plus_et10": 0.90 * arrs["pE27"] + 0.10 * arrs["pet"],
        "E38_balanced_8way": 0.5 * v2_trio + 0.5 * mw_pent,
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

    with open(MODELS / "ensemble_v8.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("Ensemble v8 — recommended priority")
    print("=" * 70)
    print(f"  E27 (current best)  → LB 0.37832")
    print(f"  Top-25 cutoff       → 0.379")
    print()
    print("  Honest take: L21 has SAME corr to E27 as MLP did (0.993).")
    print("  Adding it at small weight should give ~0.001-0.002 lift.")
    print()
    print("  PRIORITY (best ensemble bet first):")
    print("    1. E36_e27_plus_et5    — minimal ET, safest")
    print("    2. E38_balanced_8way   — structural, expands MW cluster to 5")
    print("    3. E37_e27_plus_et10   — moderate ET, slight risk")


if __name__ == "__main__":
    main()
