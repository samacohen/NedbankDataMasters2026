"""Phase 3c — Feature enrichment.

Adds features we missed in the first pass:

  - TransactionBatchDescription (8 batch types) — count + amount per type, windowed
  - Per-week recency for last 4, 8, 12, 26 weeks (counts + amounts)
  - ReversalTypeDescription — counts of reversed transactions by type
  - Active days per last 1, 3, 6 months (vs txn count over same window)
  - Recency vs typical ratio (1m count / monthly mean)

Loads the existing real_features.parquet, adds the new columns, saves
real_features_v2.parquet for downstream use.

Both synthetic and real cutoffs are processed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all  # noqa: E402

OUT = ROOT / "artifacts" / "features"
OUT.mkdir(parents=True, exist_ok=True)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def build_enrichment(
    txn: pd.DataFrame,
    customer_ids: list[str],
    history_end: pd.Timestamp,
) -> pd.DataFrame:
    """Build only the NEW features for given cutoff. Per-customer."""
    txn = txn[txn["TransactionDate"] <= history_end].copy()
    txn["abs_amount"] = txn["TransactionAmount"].abs()
    txn["days_to_cutoff"] = (history_end - txn["TransactionDate"]).dt.days

    feats = pd.DataFrame({"UniqueID": customer_ids}).set_index("UniqueID")
    eps = 1e-9

    # ---- TransactionBatchDescription (8 types) -------------------------
    print("    [BATCH] TransactionBatchDescription windowed")
    batch_types = sorted(txn["TransactionBatchDescription"].dropna().unique().tolist())
    print(f"      {len(batch_types)} batch types: {batch_types}")
    for btype in batch_types:
        slug = (
            btype.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            .replace("(", "")
            .replace(")", "")
        )
        sub = txn[txn["TransactionBatchDescription"] == btype]
        feats[f"batch_{slug}_count_all"] = (
            sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )
        feats[f"batch_{slug}_amount_all"] = (
            sub.groupby("UniqueID")["abs_amount"].sum().reindex(feats.index, fill_value=0)
        )
        for window_name, days in [("3m", 93), ("6m", 186)]:
            sw = sub[sub["days_to_cutoff"] <= days]
            feats[f"batch_{slug}_count_{window_name}"] = (
                sw.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
            )

    # ---- Per-week recency: last N weeks ---------------------------------
    print("    [WEEKLY] per-week counts/amounts last 4/8/12 weeks")
    week_windows = [(1, 7), (2, 14), (4, 28), (8, 56), (12, 84), (26, 182)]
    for label_n, days in week_windows:
        sub = txn[txn["days_to_cutoff"] <= days]
        sg = sub.groupby("UniqueID")
        feats[f"txn_count_w{label_n:02d}"] = sg.size().reindex(feats.index, fill_value=0).astype(float)
        feats[f"txn_amount_w{label_n:02d}"] = sg["abs_amount"].sum().reindex(feats.index, fill_value=0)
        feats[f"txn_amount_mean_w{label_n:02d}"] = sg["abs_amount"].mean().reindex(feats.index, fill_value=0)

    # ---- Reversal stats --------------------------------------------------
    print("    [REVERSAL] reversal type counts")
    rev_types = txn["ReversalTypeDescription"].dropna().unique().tolist()
    for rtype in sorted(rev_types):
        slug = (
            str(rtype).lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        )
        sub = txn[txn["ReversalTypeDescription"] == rtype]
        feats[f"reversal_{slug}_count_all"] = (
            sub.groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )
        feats[f"reversal_{slug}_count_3m"] = (
            sub[sub["days_to_cutoff"] <= 93]
            .groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
        )

    # ---- Active days per recent month ----------------------------------
    print("    [ACTIVITY] active txn days per window")
    txn_with_date = txn[["UniqueID", "TransactionDate", "days_to_cutoff"]].copy()
    txn_with_date["date_only"] = txn_with_date["TransactionDate"].dt.date
    for window_name, days in [("1m", 31), ("3m", 93), ("6m", 186), ("12m", 365)]:
        sub = txn_with_date[txn_with_date["days_to_cutoff"] <= days]
        feats[f"active_days_{window_name}"] = (
            sub.groupby("UniqueID")["date_only"].nunique().reindex(feats.index, fill_value=0).astype(float)
        )

    # ---- Recency vs typical ratios -------------------------------------
    # uses the existing windowed counts (after this script we'll re-merge)
    # We calculate them here: ratios of count_1m vs typical (count_12m / 12)
    g_all = txn.groupby("UniqueID")
    txn_count_all = g_all.size().reindex(feats.index, fill_value=0).astype(float)
    txn_count_1m = txn[txn["days_to_cutoff"] <= 31].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    txn_count_3m = txn[txn["days_to_cutoff"] <= 93].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    txn_count_12m = txn[txn["days_to_cutoff"] <= 365].groupby("UniqueID").size().reindex(feats.index, fill_value=0).astype(float)
    monthly_typical = txn_count_12m / 12.0
    feats["recency_vs_typical_1m"] = txn_count_1m / (monthly_typical + eps)
    feats["recency_vs_typical_3m"] = (txn_count_3m / 3.0) / (monthly_typical + eps)

    # ---- Customer concentration (txn type concentration ratio) ----------
    # already have txn_type_entropy_all, but add: dominant type proportion
    type_counts = (
        txn.groupby(["UniqueID", "TransactionTypeDescription"])
        .size()
        .unstack(fill_value=0)
    )
    type_counts = type_counts.reindex(feats.index, fill_value=0).astype(float)
    total_per_customer = type_counts.sum(axis=1) + eps
    feats["dominant_type_proportion"] = type_counts.max(axis=1) / total_per_customer
    feats["second_type_proportion"] = (
        type_counts.apply(lambda r: r.nlargest(2).iloc[1] if len(r) >= 2 else 0.0, axis=1)
    ) / total_per_customer

    # ---- Last week proportion of last month -----------------------------
    # captures whether activity is bunched in the most recent week
    feats["last_week_concentration"] = feats["txn_count_w01"] / (feats["txn_count_w04"] + eps)
    feats["last_4w_vs_3m"] = feats["txn_count_w04"] / (txn_count_3m + eps)

    feats = feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    print(f"    [ENRICHMENT] {feats.shape[1]} new features built")
    return feats.reset_index()


def main() -> None:
    banner("Phase 3c — Feature enrichment (batch, weekly, reversal, activity)")

    data = load_all()
    train_ids = data["train"]["UniqueID"].tolist()
    test_ids = data["test"]["UniqueID"].tolist()
    all_ids = train_ids + test_ids

    # build for both cutoffs
    for cutoff_label, cutoff in [
        ("synthetic", pd.Timestamp("2015-07-31")),
        ("real", pd.Timestamp("2015-10-31")),
    ]:
        banner(f"Enriching {cutoff_label} (cutoff {cutoff.date()})")
        existing = pd.read_parquet(OUT / f"{cutoff_label}_features.parquet")
        new_feats = build_enrichment(data["txn"], all_ids, cutoff)

        merged = existing.merge(new_feats, on="UniqueID", how="left")
        # ensure float64 and no NaN
        for c in merged.columns:
            if c == "UniqueID":
                continue
            merged[c] = merged[c].astype(np.float64).fillna(0.0)

        out_path = OUT / f"{cutoff_label}_features_v2.parquet"
        merged.to_parquet(out_path)
        print(f"  → saved {out_path}  shape={merged.shape}")
        print(f"     {merged.shape[1] - existing.shape[1]} new features added")


if __name__ == "__main__":
    main()
