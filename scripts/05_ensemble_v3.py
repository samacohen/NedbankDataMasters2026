"""Phase 5 v3 — 4-model ensemble: LGBM + CatBoost + Tweedie + XGBoost.

Now we have four genuinely diverse predictions on the v2 feature matrix:
  - L7  : LGBM L2-on-log         (sentinel val 0.376)
  - L8  : CatBoost L2-on-log     (sentinel val 0.382)
  - L9  : Tweedie LGBM           (sentinel val 0.394 — weakest, but different objective)
  - L10 : XGBoost L2-on-log      (sentinel val 0.378)

Different libraries and one different objective => more decorrelation than the
previous L7/L8 pair (which was 0.998 correlated).

Builds three blends:
  E4 : equal-weight L7 + L8 + L10        (top 3 strongest; skip Tweedie)
  E5 : equal-weight all four             (include Tweedie for diversity)
  E6 : weighted by inverse val RMSLE     (heavier on stronger)

Submit E4 or E6 first; E5 only if Tweedie's diversity helps.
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
    path = SUB_DIR / f"{name}__raw_local.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df.set_index("UniqueID")["next_3m_txn_count"]


def main() -> None:
    banner("Phase 5 v3 — 4-model ensemble")

    # Load each individual model's predictions
    models = {
        "L7_lgbm_v2": ("LGBM L2 v2", 0.37637),
        "L8_catboost": ("CatBoost L2 v2", 0.38156),
        "L9_tweedie_lgbm": ("Tweedie LGBM", 0.39433),
        "L10_xgboost": ("XGBoost L2 v2", 0.37785),
    }

    sample = pd.read_csv(ROOT / "SampleSubmission.csv")
    order = sample["UniqueID"].tolist()

    aligned = {}
    for name, (desc, val_score) in models.items():
        s = load_sub(name)
        if s is None:
            print(f"  SKIPPED {name} — file not found")
            continue
        aligned[name] = s.reindex(order).to_numpy(dtype=np.float64)
        print(f"  loaded {name}: val={val_score:.5f}, mean={aligned[name].mean():.2f}, median={np.median(aligned[name]):.2f}")

    # Cross-correlation matrix on log-space (cleaner for skewed data)
    banner("Pairwise log-prediction correlations")
    names = list(aligned.keys())
    cm = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            cm.loc[a, b] = np.corrcoef(np.log1p(aligned[a]), np.log1p(aligned[b]))[0, 1]
    print(cm.round(4).to_string())

    # =====================================================================
    # E4: equal-weight L7 + L8 + L10 (skip Tweedie)
    # =====================================================================
    banner("E4 — equal-weight L7 + L8 + L10 (top 3 strongest)")
    e4 = (aligned["L7_lgbm_v2"] + aligned["L8_catboost"] + aligned["L10_xgboost"]) / 3.0
    e4 = np.maximum(e4, 0.0)
    print(f"  E4 stats: min={e4.min():.2f} max={e4.max():.2f} mean={e4.mean():.2f} median={np.median(e4):.2f}")
    e4_paths = make_submission(order, e4, "E4_avg_l7_l8_l10")

    # =====================================================================
    # E5: equal-weight all four
    # =====================================================================
    banner("E5 — equal-weight all 4")
    e5 = (
        aligned["L7_lgbm_v2"]
        + aligned["L8_catboost"]
        + aligned["L9_tweedie_lgbm"]
        + aligned["L10_xgboost"]
    ) / 4.0
    e5 = np.maximum(e5, 0.0)
    print(f"  E5 stats: min={e5.min():.2f} max={e5.max():.2f} mean={e5.mean():.2f} median={np.median(e5):.2f}")
    e5_paths = make_submission(order, e5, "E5_avg_all4")

    # =====================================================================
    # E6: inverse-val-RMSLE weights
    # =====================================================================
    banner("E6 — weighted by inverse-val-RMSLE")
    val_scores = np.array([0.37637, 0.38156, 0.39433, 0.37785])
    keys = ["L7_lgbm_v2", "L8_catboost", "L9_tweedie_lgbm", "L10_xgboost"]
    inv = 1.0 / val_scores
    weights = inv / inv.sum()
    e6 = sum(w * aligned[k] for w, k in zip(weights, keys))
    e6 = np.maximum(e6, 0.0)
    for k, w in zip(keys, weights):
        print(f"  weight {k:25s} = {w:.4f}")
    print(f"  E6 stats: min={e6.min():.2f} max={e6.max():.2f} mean={e6.mean():.2f} median={np.median(e6):.2f}")
    e6_paths = make_submission(order, e6, "E6_weighted_all4")

    # =====================================================================
    # E7: heavier weight on L7 (best val), light Tweedie
    # =====================================================================
    banner("E7 — heavy L7, equal L8/L10, light Tweedie (manual weights)")
    w_l7, w_l8, w_l10, w_l9 = 0.40, 0.25, 0.25, 0.10
    e7 = (
        w_l7 * aligned["L7_lgbm_v2"]
        + w_l8 * aligned["L8_catboost"]
        + w_l10 * aligned["L10_xgboost"]
        + w_l9 * aligned["L9_tweedie_lgbm"]
    )
    e7 = np.maximum(e7, 0.0)
    print(f"  weights: L7={w_l7}, L8={w_l8}, L10={w_l10}, L9={w_l9}")
    print(f"  E7 stats: min={e7.min():.2f} max={e7.max():.2f} mean={e7.mean():.2f} median={np.median(e7):.2f}")
    e7_paths = make_submission(order, e7, "E7_heavy_l7")

    summary = {
        "models": {k: {"description": models[k][0], "val_rmsle": float(models[k][1])} for k in aligned},
        "log_correlation_matrix": cm.to_dict(),
        "submissions": {
            "E4_avg_l7_l8_l10": str(e4_paths["log1p_zindi"].relative_to(ROOT)),
            "E5_avg_all4": str(e5_paths["log1p_zindi"].relative_to(ROOT)),
            "E6_weighted_all4": str(e6_paths["log1p_zindi"].relative_to(ROOT)),
            "E7_heavy_l7": str(e7_paths["log1p_zindi"].relative_to(ROOT)),
        },
    }
    with open(OUT_MODELS / "ensemble_v3.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 5 v3 ensemble summary")
    print("  Recommended order to submit:")
    print(f"    1. E4_avg_l7_l8_l10  — cleanest, top-3 strongest models equal-weight")
    print(f"    2. E7_heavy_l7        — manual weights favoring L7")
    print(f"    3. E6_weighted_all4   — formal weighting incl. Tweedie")
    print(f"    4. E5_avg_all4        — equal-weight all 4 (sanity)")


if __name__ == "__main__":
    main()
