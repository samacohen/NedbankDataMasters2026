"""Phase 5 — Ensemble of multiple LGBM/CatBoost submissions.

Combines test predictions from our strongest models. Two outputs:

  - E1_simple_avg : equal-weight blend of available LGBM + CatBoost models
  - E2_weighted   : weighted by inverse val RMSLE (sanity)

We take simple count-space averaging since predictions are non-negative and
the metric is RMSLE (log-space RMSE). Blending after expm1 is well-defined.

Strategy: ensemble L3 (v1 features, our LB best) + L7 (v2 features, best val) +
L8 (CatBoost on v2). Three diverse signals on overlapping feature sets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission  # noqa: E402

OUT_MODELS = ROOT / "artifacts" / "models"
SUB_DIR = ROOT / "artifacts" / "submissions"


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def load_sub(name: str) -> pd.Series:
    """Load raw-format submission CSV (count space) and return Series indexed by UniqueID."""
    path = SUB_DIR / f"{name}__raw_local.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df.set_index("UniqueID")["next_3m_txn_count"]


def main() -> None:
    banner("Phase 5 — Ensemble of LGBM + CatBoost submissions")

    # Load all available test predictions
    candidates = [
        ("L3_lgbm_tuned", "v1 features, multi-seed (LB 0.398)"),
        ("L7_lgbm_v2", "v2 enriched features, multi-seed bag of 7"),
        ("L8_catboost", "CatBoost on v2, multi-seed bag of 5"),
        ("L5_lgbm_kfold", "5-fold CV — slightly worse LB"),
    ]
    available = {}
    for name, desc in candidates:
        s = load_sub(name)
        if s is not None:
            available[name] = s
            print(f"  loaded {name}: {len(s)} preds, mean={s.mean():.2f}, median={s.median():.2f}")
        else:
            print(f"  skipped {name}: not found")

    # use a canonical UniqueID order from sample submission
    sample = pd.read_csv(ROOT / "SampleSubmission.csv")
    order = sample["UniqueID"].tolist()

    # align all predictions to canonical order
    aligned = {name: s.reindex(order).to_numpy(dtype=np.float64) for name, s in available.items()}

    if "L7_lgbm_v2" not in aligned or "L8_catboost" not in aligned:
        print("\n  insufficient submissions for ensemble (need L7 + L8). Exiting.")
        return

    # =====================================================================
    # E1: simple average of L7 + L8 (the two strongest v2-feature models)
    # =====================================================================
    banner("E1 — simple average L7 + L8")
    e1 = (aligned["L7_lgbm_v2"] + aligned["L8_catboost"]) / 2.0
    e1 = np.maximum(e1, 0.0)
    print(f"  E1 stats: min={e1.min():.2f} max={e1.max():.2f} mean={e1.mean():.2f} median={np.median(e1):.2f}")
    correl_l7_l8 = np.corrcoef(np.log1p(aligned["L7_lgbm_v2"]), np.log1p(aligned["L8_catboost"]))[0, 1]
    print(f"  log-pred correlation between L7 and L8: {correl_l7_l8:.4f}")
    print(f"  (lower correlation = more diversity = better ensemble lift)")

    # =====================================================================
    # E2: 3-model average L3 + L7 + L8
    # =====================================================================
    banner("E2 — 3-model average L3 + L7 + L8")
    if "L3_lgbm_tuned" in aligned:
        e2 = (aligned["L3_lgbm_tuned"] + aligned["L7_lgbm_v2"] + aligned["L8_catboost"]) / 3.0
        e2 = np.maximum(e2, 0.0)
        print(f"  E2 stats: min={e2.min():.2f} max={e2.max():.2f} mean={e2.mean():.2f} median={np.median(e2):.2f}")
        correl_l3_l7 = np.corrcoef(np.log1p(aligned["L3_lgbm_tuned"]), np.log1p(aligned["L7_lgbm_v2"]))[0, 1]
        correl_l3_l8 = np.corrcoef(np.log1p(aligned["L3_lgbm_tuned"]), np.log1p(aligned["L8_catboost"]))[0, 1]
        print(f"  log-pred correlations: L3-L7={correl_l3_l7:.4f}, L3-L8={correl_l3_l8:.4f}")

    # =====================================================================
    # E3: weighted by perceived strength (LB if known, else val rmsle)
    # =====================================================================
    banner("E3 — weighted blend favoring stronger model")
    # Heavier weight on L7 (best val). L8 for diversity. Light L3.
    if "L3_lgbm_tuned" in aligned:
        w_l3, w_l7, w_l8 = 0.20, 0.50, 0.30
        e3 = (
            w_l3 * aligned["L3_lgbm_tuned"]
            + w_l7 * aligned["L7_lgbm_v2"]
            + w_l8 * aligned["L8_catboost"]
        )
    else:
        w_l7, w_l8 = 0.6, 0.4
        e3 = w_l7 * aligned["L7_lgbm_v2"] + w_l8 * aligned["L8_catboost"]
    e3 = np.maximum(e3, 0.0)
    weights_used = [("L3", w_l3)] if "w_l3" in locals() else []
    weights_used += [("L7", w_l7), ("L8", w_l8)]
    print("  weights: " + ", ".join([f"{k}={v:.2f}" for k, v in weights_used]))
    print(f"  E3 stats: min={e3.min():.2f} max={e3.max():.2f} mean={e3.mean():.2f} median={np.median(e3):.2f}")

    # =====================================================================
    # Save submissions
    # =====================================================================
    banner("Save ensemble submissions")
    e1_paths = make_submission(order, e1, "E1_avg_l7_l8")
    if "L3_lgbm_tuned" in aligned:
        e2_paths = make_submission(order, e2, "E2_avg_l3_l7_l8")
        e3_paths = make_submission(order, e3, "E3_weighted_l3_l7_l8")
    else:
        e2_paths = e3_paths = None

    summary = {
        "available_models": list(aligned.keys()),
        "log_correlations": {
            "L7_L8": float(correl_l7_l8),
            "L3_L7": float(correl_l3_l7) if "L3_lgbm_tuned" in aligned else None,
            "L3_L8": float(correl_l3_l8) if "L3_lgbm_tuned" in aligned else None,
        },
        "ensembles": {
            "E1_avg_l7_l8": str(e1_paths["log1p_zindi"].relative_to(ROOT)),
            "E2_avg_l3_l7_l8": (
                str(e2_paths["log1p_zindi"].relative_to(ROOT)) if e2_paths else None
            ),
            "E3_weighted_l3_l7_l8": (
                str(e3_paths["log1p_zindi"].relative_to(ROOT)) if e3_paths else None
            ),
        },
    }
    with open(OUT_MODELS / "ensemble_v2.json", "w") as f:
        json.dump(summary, f, indent=2)

    banner("Phase 5 ensemble summary")
    print("  Three ensemble candidates created. Recommended order to submit:")
    print(f"    1. E1_avg_l7_l8       (cleanest, two v2-feature models)")
    if e2_paths:
        print(f"    2. E3_weighted_l3_l7_l8 (uses LB-strongest L3 lightly weighted)")
        print(f"    3. E2_avg_l3_l7_l8    (equal-weight 3-way)")
    print("\n  Sam: upload one of these and tell me the score; I'll iterate.")


if __name__ == "__main__":
    main()
