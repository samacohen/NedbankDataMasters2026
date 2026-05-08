"""Phase 5 — Ensemble v6: 7-model blends with MLP added.

MLP correlation profile (Pearson):
  vs L7/L8/L10 (v2 trio)      : 0.974-0.979  — modest decorrelation
  vs L14/L16/L17 (MW trio)    : 0.991-0.994  — high (same training data)
  vs E22 (current best)       : 0.993

MLP is "honorary MW model" — trained on same 4-window stack so it learns the
same target distribution, but with a smooth-manifold inductive bias instead
of axis-aligned splits. Realistically a small additive: ensembles should give
a ~0.001-0.002 LB improvement, not a big jump.

Cluster structure for weight design:
  Cluster A (v2):  L7, L8, L10           — internal corr 0.997+
  Cluster B (MW+): L14, L16, L17, MLP    — internal corr 0.99+

Candidates produced (ordered by confidence in beating E22):
  E27 : balanced clusters — 0.5 * avg(L7,L8,L10) + 0.5 * avg(L14,L16,L17,MLP)
        Mirrors E22 structure but expands cluster B to 4 models.
  E28 : equal 7-way mean (3/7 v2 + 4/7 MW-cluster — slightly MW-tilted)
  E29 : E22 with MLP appended at 10%: 0.45·v2_trio + 0.45·MW_trio + 0.10·MLP
        Most conservative — tiny MLP weight, mostly keeps E22 recipe intact.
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
    print("Phase 5 — Ensemble v6: 7-model blends w/ MLP")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    pmlp = load_pred("L18_mlp_mw")

    base_ids = p7.index.tolist()
    arrays = {
        "p7": p7.loc[base_ids].to_numpy(),
        "p8": p8.loc[base_ids].to_numpy(),
        "p10": p10.loc[base_ids].to_numpy(),
        "p14": p14.loc[base_ids].to_numpy(),
        "p16": p16.loc[base_ids].to_numpy(),
        "p17": p17.loc[base_ids].to_numpy(),
        "pmlp": pmlp.loc[base_ids].to_numpy(),
    }
    g = arrays  # short alias

    # Building blocks
    v2_trio = (g["p7"] + g["p8"] + g["p10"]) / 3.0
    mw_trio = (g["p14"] + g["p16"] + g["p17"]) / 3.0
    mw_quad = (g["p14"] + g["p16"] + g["p17"] + g["pmlp"]) / 4.0

    candidates = {
        # E27 — balanced clusters: 0.5 * v2_trio + 0.5 * mw_quad
        # = 1/6 each L7,L8,L10 + 1/8 each L14,L16,L17,MLP
        "E27_balanced_w_mlp": 0.5 * v2_trio + 0.5 * mw_quad,

        # E28 — equal 7-way mean (3/7 v2 + 4/7 MW-cluster, slightly MW-tilted)
        "E28_avg_7way": (
            g["p7"] + g["p8"] + g["p10"] + g["p14"] + g["p16"] + g["p17"] + g["pmlp"]
        ) / 7.0,

        # E29 — E22 with MLP added at 10%, mostly keeps E22 recipe
        "E29_e22_plus_mlp10": 0.45 * v2_trio + 0.45 * mw_trio + 0.10 * g["pmlp"],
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

    with open(MODELS / "ensemble_v6.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("Ensemble v6 — recommended upload priority")
    print("=" * 70)
    print(f"  E22 (current best)       → LB 0.3797")
    print(f"  Top-25 cutoff           → 0.379  (gap = 0.0007)")
    print()
    print("  PRIORITY (best ensemble bet first):")
    print()
    print("    1. E27_balanced_w_mlp   — keeps E22 cluster structure, expands MW side")
    print("    2. E29_e22_plus_mlp10   — most conservative, MLP at 10%")
    print("    3. E28_avg_7way         — equal 7-way (skewed toward MW cluster)")
    print()
    print("  Honest expectation: ~0.0010-0.0020 improvement at best, may match.")
    print("  If E27 doesn't break 0.379, consider hyperparameter-diverse LGBM next.")


if __name__ == "__main__":
    main()
