"""Phase 5 — Ensemble v4: blend L14 (multi-window LGBM) with the v2 trio.

L14 standalone LB is 0.3880 (slightly worse than L7's 0.3875), but it's the
LEAST correlated model in our pool — Pearson 0.983-0.988 vs the v2 trio
(L7, L8, L10) which sit at 0.997 with each other. That decorrelation is
exactly what an ensemble exploits.

Ensemble candidates produced here:
  E9  : avg(L7, L8, L10, L14)                      - simple 4-way mean
  E10 : 0.40*L7 + 0.25*L8 + 0.25*L10 + 0.10*L14    - small L14 weight
  E11 : 0.30*L7 + 0.25*L8 + 0.25*L10 + 0.20*L14    - moderate L14
  E12 : 0.25*L7 + 0.20*L8 + 0.20*L10 + 0.35*L14    - heavy L14
  E13 : avg(E4, L14)                               - dilute current best with L14

Outputs submission CSVs and a JSON manifest. Sam picks 1-2 to upload.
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


def load_pred(name: str) -> pd.DataFrame:
    df = pd.read_csv(SUB / f"{name}__raw_local.csv")
    df = df.rename(columns={"next_3m_txn_count": "pred"})
    df["UniqueID"] = df["UniqueID"].astype(str)
    return df


def main() -> None:
    print("\n" + "=" * 70)
    print("Phase 5 — Ensemble v4 (introducing L14 multi-window)")
    print("=" * 70)

    l7 = load_pred("L7_lgbm_v2")
    l8 = load_pred("L8_catboost")
    l10 = load_pred("L10_xgboost")
    l14 = load_pred("L14_lgbm_mw")
    e4 = load_pred("E4_avg_l7_l8_l10")

    # align all on l7's customer order
    base = l7[["UniqueID"]].copy()
    p7 = l7.set_index("UniqueID").loc[base["UniqueID"], "pred"].to_numpy()
    p8 = l8.set_index("UniqueID").loc[base["UniqueID"], "pred"].to_numpy()
    p10 = l10.set_index("UniqueID").loc[base["UniqueID"], "pred"].to_numpy()
    p14 = l14.set_index("UniqueID").loc[base["UniqueID"], "pred"].to_numpy()
    pE4 = e4.set_index("UniqueID").loc[base["UniqueID"], "pred"].to_numpy()
    test_ids = base["UniqueID"].tolist()

    print("\nIndividual standalone reference:")
    print(f"  L7  (lgbm v2     ): LB 0.3875  pred mean={p7.mean():.2f}  med={np.median(p7):.2f}")
    print(f"  L8  (catboost v2 ): not solo   pred mean={p8.mean():.2f}  med={np.median(p8):.2f}")
    print(f"  L10 (xgboost v2  ): not solo   pred mean={p10.mean():.2f}  med={np.median(p10):.2f}")
    print(f"  L14 (lgbm mw     ): LB 0.3880  pred mean={p14.mean():.2f}  med={np.median(p14):.2f}")
    print(f"  E4  (avg trio    ): LB 0.3833  pred mean={pE4.mean():.2f}  med={np.median(pE4):.2f}")

    # Helper: geometric mean = exp(mean(log1p(p))) - 1, the metric-aligned blend.
    # RMSLE penalizes errors in log1p space, so averaging there is the right thing.
    def gmean(*arrs_w):
        # arrs_w: list of (array, weight) tuples
        log_terms = [w * np.log1p(np.maximum(a, 0.0)) for a, w in arrs_w]
        return np.maximum(np.expm1(np.sum(log_terms, axis=0)), 0.0)

    candidates = {
        # Arithmetic-mean blends (mirror E11's recipe explored at different L14 weights)
        "E9_avg_4way": 0.25 * p7 + 0.25 * p8 + 0.25 * p10 + 0.25 * p14,
        "E10_small_l14": 0.40 * p7 + 0.25 * p8 + 0.25 * p10 + 0.10 * p14,
        "E11_mod_l14": 0.30 * p7 + 0.25 * p8 + 0.25 * p10 + 0.20 * p14,
        "E12_heavy_l14": 0.25 * p7 + 0.20 * p8 + 0.20 * p10 + 0.35 * p14,
        "E13_e4_plus_l14": 0.5 * pE4 + 0.5 * p14,
        # Geometric-mean blends — same weights as E11, log-space averaging
        "E14_geo_mod_l14": gmean((p7, 0.30), (p8, 0.25), (p10, 0.25), (p14, 0.20)),
        "E15_geo_4way": gmean((p7, 0.25), (p8, 0.25), (p10, 0.25), (p14, 0.25)),
        "E16_geo_heavy_l14": gmean((p7, 0.25), (p8, 0.20), (p10, 0.20), (p14, 0.35)),
    }

    summary = {}
    for name, pred in candidates.items():
        # geometric (ensemble-on-log) variant could go here; try simple mean first
        pred = np.maximum(pred, 0.0)
        paths = make_submission(test_ids, pred, name)
        summary[name] = {
            "mean": float(pred.mean()),
            "median": float(np.median(pred)),
            "min": float(pred.min()),
            "max": float(pred.max()),
            "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
        }

    with open(MODELS / "ensemble_v4.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("Ensemble v4 summary")
    print("=" * 70)
    print(f"  current best   : E4 (avg L7 L8 L10) → LB 0.3833")
    print(f"  L14 standalone : LB 0.3880  (most decorrelated → ensemble candidate)")
    print()
    print("  Recommended upload order (best ensemble bet first):")
    print("    1. E11_mod_l14    — moderate L14 weight, balanced")
    print("    2. E9_avg_4way    — simple equal mean")
    print("    3. E13_e4_plus_l14 — dilutes current best with L14")
    print()
    print("  If E11/E9 beats 0.3833, multi-window earned its keep via diversity.")


if __name__ == "__main__":
    main()
