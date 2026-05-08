"""Phase 24 — Ensembles with L27 (demo+fin only LGBM, MOST decorrelated).

L27 correlation profile (Pearson):
  vs L7 (LGBM v2)        : 0.795 — STRONG decorrelation
  vs L14 (LGBM-MW)       : 0.841
  vs L16 (CatBoost-MW)   : 0.867
  vs L17 (XGBoost-MW)    : 0.861
  vs MLP                 : 0.843
  vs E27                 : 0.834 — best decorrelation we've ever found

Standalone weak (sentinel rmsle 0.645, pred mean 120 vs target ~145), but
decorrelation is 3x stronger than AR(p) was. The math: lower correlation
× moderately higher rmsle could net out positive in ensemble.

Candidates:
  E100 : 0.95 * E27 + 0.05 * L27   — minimal L27, safest
  E101 : 0.90 * E27 + 0.10 * L27   — modest L27
  E102 : 0.85 * E27 + 0.15 * L27   — heavier
  E103 : 0.45 * v2_trio + 0.45 * mw_quad + 0.10 * L27  — L27 as 3rd cluster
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
    print("Phase 24 — L27-blended ensembles")
    print("=" * 70)

    p7 = load_pred("L7_lgbm_v2")
    p8 = load_pred("L8_catboost")
    p10 = load_pred("L10_xgboost")
    p14 = load_pred("L14_lgbm_mw")
    p16 = load_pred("L16_catboost_mw")
    p17 = load_pred("L17_xgboost_mw")
    pmlp = load_pred("L18_mlp_mw")
    p27 = load_pred("L27_lgbm_demo_fin")
    pE27 = load_pred("E27_balanced_w_mlp")

    base_ids = p7.index.tolist()
    arrs = {n: s.loc[base_ids].to_numpy() for n, s in [
        ("p7", p7), ("p8", p8), ("p10", p10), ("p14", p14),
        ("p16", p16), ("p17", p17), ("pmlp", pmlp), ("p27", p27), ("pE27", pE27),
    ]}

    v2_trio = (arrs["p7"] + arrs["p8"] + arrs["p10"]) / 3.0
    mw_quad = (arrs["p14"] + arrs["p16"] + arrs["p17"] + arrs["pmlp"]) / 4.0

    candidates = {
        "E100_e27_l27_5pct": 0.95 * arrs["pE27"] + 0.05 * arrs["p27"],
        "E101_e27_l27_10pct": 0.90 * arrs["pE27"] + 0.10 * arrs["p27"],
        "E102_e27_l27_15pct": 0.85 * arrs["pE27"] + 0.15 * arrs["p27"],
        "E103_3cluster_l27_10pct": 0.45 * v2_trio + 0.45 * mw_quad + 0.10 * arrs["p27"],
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

    with open(MODELS / "ensemble_v9_l27.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Recommendations ===")
    print("  E100 (5% L27)   — minimal, lowest risk")
    print("  E101 (10% L27)  — moderate, best EV given high decorrelation")
    print("  E102 (15% L27)  — aggressive")
    print("  E103 (3-cluster) — structurally cleanest")


if __name__ == "__main__":
    main()
