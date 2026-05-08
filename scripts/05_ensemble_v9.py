"""Phase 5 — Ensemble v9: aggregation-function variants.

Stop adding models. Try different ways of COMBINING the existing predictions.
RMSLE is robust to outliers in log-space, so median/trimmed-mean of model
predictions can sometimes beat arithmetic mean when models occasionally make
extreme calls.

Pred max comparison shows model outlier behavior:
  E27 (mean of 7): max 1723
  L14 LGBM-MW    : max 1889
  L16 CatBoost-MW: max 3031
  L17 XGBoost-MW : max 2916
  L18 MLP-MW     : max 2420
  L21 ExtraTrees : max 1368
  L22 QLGBM      : max 976
  L23 Wider MLP  : max 2173

L16/L17/L18 make occasional very-high predictions. Median of multiple models
would suppress these outliers. If the true target rarely matches such extreme
predictions, median wins; if some customers DO have extreme activity and the
extreme predictions are RIGHT, median underestimates them.

Candidates:
  E50 : per-customer median of base 7 (L7,L8,L10,L14,L16,L17,MLP)
  E51 : per-customer trimmed mean (drop top + bottom, avg middle 5) of base 7
  E52 : rank-average of base 7 (convert each to rank, avg ranks, map back via E27)
  E53 : E27 weighted-blend with median: 0.7 * E27 + 0.3 * E50
  E54 : per-customer median of all 8 (base 7 + L21 ExtraTrees, since ET caps the high tail)
  E55 : log-space median (median of log1p preds, then expm1)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission  # noqa: E402

SUB = ROOT / "artifacts" / "submissions"
MODELS = ROOT / "artifacts" / "models"


def load_pred(name):
    df = pd.read_csv(SUB / f"{name}__raw_local.csv")
    df["UniqueID"] = df["UniqueID"].astype(str)
    return df.set_index("UniqueID")["next_3m_txn_count"]


def rank_avg(arrs):
    """Rank-average: convert each prediction to its rank, average ranks,
    then map back to value via the average rank's percentile of the mean prediction."""
    ranks = np.column_stack([
        stats.rankdata(a, method="average") for a in arrs
    ])
    avg_rank = ranks.mean(axis=1)
    # map avg_rank back via the mean predictions sorted at that rank percentile
    mean_pred = np.mean(arrs, axis=0)
    mean_sorted = np.sort(mean_pred)
    n = len(mean_pred)
    # pct rank in 0..1
    pct = (avg_rank - 1) / (n - 1)
    idx = np.clip((pct * (n - 1)).astype(int), 0, n - 1)
    return mean_sorted[idx]


def main():
    print("\n" + "=" * 70)
    print("Phase 5 — Ensemble v9: aggregation-function variants")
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
    arrs = [s.loc[base_ids].to_numpy() for s in (p7, p8, p10, p14, p16, p17, pmlp)]
    arrs_8 = arrs + [pet.loc[base_ids].to_numpy()]
    pE27_arr = pE27.loc[base_ids].to_numpy()

    stack_7 = np.column_stack(arrs)        # shape (3584, 7)
    stack_8 = np.column_stack(arrs_8)      # shape (3584, 8)

    # Per-customer aggregations
    median_7 = np.median(stack_7, axis=1)
    median_8 = np.median(stack_8, axis=1)

    # trimmed mean: drop top and bottom, average remaining
    sorted_7 = np.sort(stack_7, axis=1)
    trimmed_7 = sorted_7[:, 1:-1].mean(axis=1)  # drop min & max, avg middle 5

    # rank average across base 7
    rank_7 = rank_avg(arrs)

    # log-space median
    log_stack_7 = np.log1p(np.maximum(stack_7, 0.0))
    log_median_7 = np.median(log_stack_7, axis=1)
    expm1_log_median = np.expm1(log_median_7)

    candidates = {
        "E50_median_7":           median_7,
        "E51_trimmed_mean_7":     trimmed_7,
        "E52_rank_avg_7":         rank_7,
        "E53_e27_blend_median":   0.70 * pE27_arr + 0.30 * median_7,
        "E54_median_8_with_et":   median_8,
        "E55_log_median_7":       expm1_log_median,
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

    with open(MODELS / "ensemble_v9.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Quick differential check vs E27
    print("\n=== Difference from E27 (per-customer) ===")
    for name, pred in candidates.items():
        pred = np.maximum(pred, 0.0)
        diff = pred - pE27_arr
        print(f"  {name:25s} mean_diff={diff.mean():+6.2f}  "
              f"abs_mean={np.abs(diff).mean():5.2f}  "
              f"max_diff={np.abs(diff).max():6.1f}")

    print("\n" + "=" * 70)
    print("Recommended priority")
    print("=" * 70)
    print(f"  E27 (current best)  → LB 0.37832")
    print()
    print("  PRIORITY:")
    print("    1. E51_trimmed_mean_7    — most principled (suppresses outliers, keeps signal)")
    print("    2. E55_log_median_7      — log-space median, RMSLE-aligned")
    print("    3. E50_median_7          — pure median (more aggressive outlier suppression)")
    print("    4. E53_e27_blend_median  — hedge: 70% E27 + 30% median, lowest risk")
    print()
    print("  E51 hypothesis: outlier predictions from L16/L17/MLP get dropped per customer,")
    print("  while the consensus of the middle 5 models survives. Should be SLIGHTLY")
    print("  different from E27 mean — ~0.5-2% per-customer adjustments.")


if __name__ == "__main__":
    main()
