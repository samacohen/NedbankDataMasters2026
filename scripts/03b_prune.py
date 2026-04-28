"""Phase 3 closing step (FEAT-12) — feature sanity + multicollinearity pruning.

Computed on training set only:

  1. Sanity: correlations of top-30 features with target (synthetic + actual)
  2. Pairwise feature correlations (training set)
  3. For each pair |corr| > 0.95, drop whichever has lower |corr| with target

Saves pruned matrices to:
  artifacts/features/synthetic_features_pruned.parquet
  artifacts/features/real_features_pruned.parquet
  artifacts/models/feature_pruning.json   (audit log)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, build_synthetic_holdout, load_all  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_MODELS.mkdir(parents=True, exist_ok=True)

FEAT_FEAT_THRESHOLD = 0.95


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 3b: Feature sanity + multicollinearity pruning")

    # Load matrices and Train labels
    synth = pd.read_parquet(OUT_FEATURES / "synthetic_features.parquet")
    real = pd.read_parquet(OUT_FEATURES / "real_features.parquet")
    data = load_all()
    train_ids = data["train"]["UniqueID"].tolist()

    print(f"  synth shape: {synth.shape}, real shape: {real.shape}")

    # Synthetic targets for sanity check (Aug-Oct 2015 counts) for ALL customers
    synth_target_df = build_synthetic_holdout(data["txn"], train_ids + data["test"]["UniqueID"].tolist())
    synth_target_train = synth_target_df[synth_target_df["UniqueID"].isin(train_ids)][
        ["UniqueID", "holdout_target"]
    ]

    # Build TRAIN slice (only train customers) — pruning happens on train only
    train_synth = synth[synth["UniqueID"].isin(train_ids)].copy()
    train_real = real[real["UniqueID"].isin(train_ids)].copy()

    # Attach BOTH targets to the synth matrix
    train_synth = train_synth.merge(synth_target_train, on="UniqueID")
    train_synth = train_synth.merge(
        data["train"][["UniqueID", "next_3m_txn_count"]], on="UniqueID"
    ).rename(columns={"next_3m_txn_count": "actual_target"})

    # ------------------------------------------------------------------
    # 1. Sanity: top-30 features by |corr| with each target
    # ------------------------------------------------------------------
    banner("1. Sanity — top features by |corr| with targets (training set only)")

    feature_cols = [c for c in train_synth.columns if c not in ("UniqueID", "holdout_target", "actual_target")]
    log_synth_target = np.log1p(train_synth["holdout_target"])
    log_actual_target = np.log1p(train_synth["actual_target"])

    target_corrs = pd.DataFrame(
        {
            "feature": feature_cols,
            "log_corr_synthetic_target": [
                train_synth[c].corr(log_synth_target) for c in feature_cols
            ],
            "log_corr_actual_target": [
                train_real.assign(actual_target=train_synth["actual_target"].values)[c].corr(
                    np.log1p(train_synth["actual_target"])
                )
                for c in feature_cols
            ],
        }
    )
    target_corrs["abs_corr_synthetic"] = target_corrs["log_corr_synthetic_target"].abs()
    target_corrs["abs_corr_actual"] = target_corrs["log_corr_actual_target"].abs()

    print("\n  Top 30 features by |log-corr with synthetic target| (built from cutoff 2015-07-31):")
    top_synth = target_corrs.nlargest(30, "abs_corr_synthetic")[
        ["feature", "log_corr_synthetic_target", "log_corr_actual_target"]
    ]
    print(top_synth.to_string(index=False))

    print("\n  Top 30 features by |log-corr with ACTUAL train target| (built from cutoff 2015-10-31):")
    top_actual = target_corrs.nlargest(30, "abs_corr_actual")[
        ["feature", "log_corr_synthetic_target", "log_corr_actual_target"]
    ]
    print(top_actual.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Multicollinearity pruning (synthetic features, training set only)
    # ------------------------------------------------------------------
    # The pruning decision is made on the SYNTHETIC matrix, on TRAIN customers,
    # using the SYNTHETIC target. Same decision applied to both matrices.
    banner(f"2. Pairwise feature correlation pruning (threshold |corr| > {FEAT_FEAT_THRESHOLD})")

    X_train = train_synth[feature_cols]
    y_train = log_synth_target

    # |feat-target| correlations (used as pruning tiebreaker)
    target_corr_abs = X_train.apply(lambda x: abs(x.corr(y_train))).fillna(0.0)

    # |feat-feat| correlation matrix (upper triangle only)
    print(f"  computing {len(feature_cols)} x {len(feature_cols)} corr matrix...")
    feat_corr = X_train.corr().abs()
    upper_mask = np.triu(np.ones(feat_corr.shape, dtype=bool), k=1)
    upper = feat_corr.where(upper_mask)

    # Stack to (a, b) pairs and filter > threshold
    high_pairs = (
        upper.stack()
        .reset_index()
        .rename(columns={"level_0": "f1", "level_1": "f2", 0: "corr"})
    )
    high_pairs = high_pairs[high_pairs["corr"] > FEAT_FEAT_THRESHOLD].sort_values(
        "corr", ascending=False
    )

    print(f"  found {len(high_pairs)} feature pairs with |corr| > {FEAT_FEAT_THRESHOLD}")
    if len(high_pairs) > 0:
        print(f"  highest 10:")
        for _, row in high_pairs.head(10).iterrows():
            print(f"    {row['f1']:45s} ↔ {row['f2']:45s}  corr={row['corr']:.4f}")

    # Pruning: walk pairs descending; for each, drop the one with lower |target_corr|
    dropped: set[str] = set()
    audit: list[dict] = []
    for _, row in high_pairs.iterrows():
        f1, f2, c = row["f1"], row["f2"], row["corr"]
        if f1 in dropped or f2 in dropped:
            continue
        # tiebreaker: keep the higher |target_corr|
        tc1 = target_corr_abs[f1]
        tc2 = target_corr_abs[f2]
        if tc1 >= tc2:
            dropped.add(f2)
            kept, drop_choice = f1, f2
        else:
            dropped.add(f1)
            kept, drop_choice = f2, f1
        audit.append(
            {
                "kept": kept,
                "dropped": drop_choice,
                "feat_feat_corr": float(c),
                "target_corr_kept": float(target_corr_abs[kept]),
                "target_corr_dropped": float(target_corr_abs[drop_choice]),
            }
        )

    kept_features = [c for c in feature_cols if c not in dropped]
    print(f"\n  pruning result: dropped {len(dropped)} of {len(feature_cols)} → {len(kept_features)} kept")

    # ------------------------------------------------------------------
    # 3. Save pruned matrices + audit
    # ------------------------------------------------------------------
    banner("3. Save pruned matrices")

    synth_pruned = synth[["UniqueID"] + kept_features]
    real_pruned = real[["UniqueID"] + kept_features]

    synth_pruned_path = OUT_FEATURES / "synthetic_features_pruned.parquet"
    real_pruned_path = OUT_FEATURES / "real_features_pruned.parquet"
    synth_pruned.to_parquet(synth_pruned_path)
    real_pruned.to_parquet(real_pruned_path)

    print(f"  → saved {synth_pruned_path} ({synth_pruned.shape})")
    print(f"  → saved {real_pruned_path} ({real_pruned.shape})")

    # audit log
    audit_path = OUT_MODELS / "feature_pruning.json"
    with open(audit_path, "w") as f:
        json.dump(
            {
                "feat_feat_threshold": FEAT_FEAT_THRESHOLD,
                "n_features_before": len(feature_cols),
                "n_features_after": len(kept_features),
                "n_dropped": len(dropped),
                "n_pairs_above_threshold": len(high_pairs),
                "dropped_features": sorted(dropped),
                "kept_features": kept_features,
                "audit_trail": audit,
            },
            f,
            indent=2,
        )
    print(f"  → saved {audit_path}")

    # save target correlations for downstream use
    corr_path = OUT_MODELS / "feature_target_correlations.csv"
    target_corrs.sort_values("abs_corr_actual", ascending=False).to_csv(corr_path, index=False)
    print(f"  → saved {corr_path}")

    print("\n  ✓ Phase 3b complete")


if __name__ == "__main__":
    main()
