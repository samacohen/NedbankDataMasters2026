"""Phase 7 — Multi-window target augmentation builder.

Stacks training data across 4 historical 3-month prediction windows so the
GBM learns "given features ending at any cutoff, predict next 3 months" — a
more general function. Aim: break past 0.379 LB cutoff (current best 0.3833).

Stacked windows:
    cutoff       target window           rows (pre-filter)
    2015-01-31   Feb-Apr 2015            11,944  synthetic
    2015-04-30   May-Jul 2015            11,944  synthetic
    2015-07-31   Aug-Oct 2015            11,944  synthetic
    2015-10-31   Nov 2015 - Jan 2016      8,360  real (Train.csv)

Features are v2 (the matrix that produced our best LB so far). Each cutoff
uses build_full_matrix + build_enrichment with the SAME definitions.
For 2015-07-31 and 2015-10-31, reuses existing v2 parquets.
For 2015-01-31 and 2015-04-30, builds fresh.

Adds cutoff_month numeric so the GBM can learn target-window seasonality
(Nov-Jan holiday surge vs other quarters).

Filters TRAINING rows where customer had zero pre-cutoff transactions
(no signal — these are 'joined later' rows whose 0-features → high-target
would mislead the model). Test rows are NOT filtered.

Outputs:
    artifacts/features/features_v2_2015_01.parquet      (cached)
    artifacts/features/features_v2_2015_04.parquet      (cached)
    artifacts/features/multiwindow_train_v2.parquet     [~44k × 466 + target + window_label]
    artifacts/features/multiwindow_test_v2.parquet      [3,584 × 466]
    artifacts/features/multiwindow_meta.json            row counts + columns
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all  # noqa: E402

# Reuse the existing feature builders so feature definitions stay identical.
from importlib.machinery import SourceFileLoader  # noqa: E402

_03 = SourceFileLoader("_03", str(Path(__file__).resolve().parent / "03_features.py")).load_module()
_03c = SourceFileLoader("_03c", str(Path(__file__).resolve().parent / "03c_enrich_features.py")).load_module()
build_full_matrix = _03.build_full_matrix
build_enrichment = _03c.build_enrichment

OUT = ROOT / "artifacts" / "features"
OUT.mkdir(parents=True, exist_ok=True)

WINDOWS = [
    ("2015_01", pd.Timestamp("2015-01-31")),
    ("2015_04", pd.Timestamp("2015-04-30")),
    ("2015_07", pd.Timestamp("2015-07-31")),  # cached
    ("2015_10", pd.Timestamp("2015-10-31")),  # cached
]

CACHED = {
    "2015_07": OUT / "synthetic_features_v2.parquet",
    "2015_10": OUT / "real_features_v2.parquet",
}


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def build_v2_features(data: dict, all_ids: list[str], cutoff: pd.Timestamp) -> pd.DataFrame:
    """Build v2 features (full matrix + enrichment) at the given cutoff."""
    base = build_full_matrix(data, all_ids, cutoff, f"cutoff {cutoff.date()}")
    enrich = build_enrichment(data["txn"], all_ids, cutoff)
    feats = base.merge(enrich, on="UniqueID", how="left")
    for c in feats.columns:
        if c == "UniqueID":
            continue
        feats[c] = feats[c].astype(np.float64).fillna(0.0)
    return feats


def compute_3m_target(
    txn: pd.DataFrame, customer_ids: list[str], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Compute synthetic 3-month forward txn count for the given window."""
    sub = txn[(txn["TransactionDate"] >= start) & (txn["TransactionDate"] <= end)]
    cnt = sub.groupby("UniqueID").size().rename("next_3m_txn_count")
    out = pd.DataFrame({"UniqueID": list(customer_ids)})
    out = out.merge(cnt, on="UniqueID", how="left")
    out["next_3m_txn_count"] = out["next_3m_txn_count"].fillna(0).astype(int)
    return out


def add_cutoff_features(feats: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Add window-identifier numerics so the GBM learns target seasonality."""
    feats = feats.copy()
    feats["cutoff_month"] = float(cutoff.month)
    feats["cutoff_year"] = float(cutoff.year)
    return feats


def main() -> None:
    banner("Phase 7 — Multi-window feature build")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()
    all_ids = train_ids + test_ids
    train_id_set = set(train_ids)

    print(f"  train customers: {len(train_ids)}")
    print(f"  test customers : {len(test_ids)}")
    print(f"  total          : {len(all_ids)}")

    # ---- Build / load features per window -------------------------------
    per_window_feats: dict[str, pd.DataFrame] = {}
    for label, cutoff in WINDOWS:
        if label in CACHED and CACHED[label].exists():
            print(f"\n  [{label}] loading cached {CACHED[label].name}")
            feats = pd.read_parquet(CACHED[label])
            assert set(feats["UniqueID"]) == set(all_ids), (
                f"cached {label} customer set mismatch"
            )
        else:
            cache_path = OUT / f"features_v2_{label}.parquet"
            if cache_path.exists():
                print(f"\n  [{label}] loading existing {cache_path.name}")
                feats = pd.read_parquet(cache_path)
            else:
                banner(f"Building v2 features at cutoff {cutoff.date()}")
                feats = build_v2_features(data, all_ids, cutoff)
                feats.to_parquet(cache_path)
                print(f"  → cached {cache_path.name}  shape={feats.shape}")
        per_window_feats[label] = feats

    # ---- Align columns to the most-complete schema (2015_10) ------------
    ref_cols = list(per_window_feats["2015_10"].columns)
    for label, df in per_window_feats.items():
        missing = [c for c in ref_cols if c not in df.columns]
        extra = [c for c in df.columns if c not in ref_cols]
        if missing:
            print(f"  [{label}] adding {len(missing)} missing cols (filled 0)")
            for c in missing:
                df[c] = 0.0
        if extra:
            print(f"  [{label}] dropping {len(extra)} extra cols not in 2015_10 schema")
            df = df.drop(columns=extra)
        per_window_feats[label] = df[ref_cols]
    print(f"\n  ✓ all 4 windows aligned to {len(ref_cols)} columns")

    # ---- Build targets + stack training data ----------------------------
    banner("Stacking training data")
    target_windows = {
        "2015_01": (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-04-30")),
        "2015_04": (pd.Timestamp("2015-05-01"), pd.Timestamp("2015-07-31")),
        "2015_07": (pd.Timestamp("2015-08-01"), pd.Timestamp("2015-10-31")),
        # 2015_10 target comes from Train.csv labels (Nov 2015 - Jan 2016 unobserved here)
    }

    stacked: list[pd.DataFrame] = []
    counts = {}
    for label, cutoff in WINDOWS:
        feats = per_window_feats[label]

        if label == "2015_10":
            # Real labels — only train customers (test labels are unobserved)
            tgt = train_df[["UniqueID", "next_3m_txn_count"]].copy()
            window = feats[feats["UniqueID"].isin(train_id_set)].merge(tgt, on="UniqueID", how="inner")
        else:
            start, end = target_windows[label]
            tgt = compute_3m_target(data["txn"], all_ids, start, end)
            window = feats.merge(tgt, on="UniqueID", how="inner")

        window = add_cutoff_features(window, cutoff)
        window["window_label"] = label

        # Filter zero-history rows from training (no signal, would mislead model)
        before = len(window)
        window = window[window["customer_tenure_months"] > 0].copy()
        after = len(window)
        counts[label] = {
            "before_filter": int(before),
            "after_filter": int(after),
            "dropped_zero_history": int(before - after),
            "target_mean": float(window["next_3m_txn_count"].mean()),
            "target_median": float(window["next_3m_txn_count"].median()),
            "target_zero_frac": float((window["next_3m_txn_count"] == 0).mean()),
        }
        print(f"  {label}: {before} → {after}  "
              f"target mean={counts[label]['target_mean']:.2f}, "
              f"zero%={counts[label]['target_zero_frac']*100:.1f}%")
        stacked.append(window)

    train_stack = pd.concat(stacked, ignore_index=True)
    print(f"\n  ✓ stacked: {len(train_stack)} rows × {train_stack.shape[1]} cols")

    # ---- Build test features (2015-10-31 cutoff for test customers) ----
    banner("Building test feature matrix (cutoff 2015-10-31)")
    real_feats = per_window_feats["2015_10"]
    test_feats = real_feats[real_feats["UniqueID"].isin(test_ids)].copy()
    test_feats = test_feats.set_index("UniqueID").reindex(test_ids).reset_index()
    test_feats = add_cutoff_features(test_feats, pd.Timestamp("2015-10-31"))
    print(f"  test shape: {test_feats.shape}")

    # ---- Verify alignment between train and test -----------------------
    train_feat_cols = [
        c for c in train_stack.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label")
    ]
    test_feat_cols = [c for c in test_feats.columns if c != "UniqueID"]
    missing_in_test = set(train_feat_cols) - set(test_feat_cols)
    extra_in_test = set(test_feat_cols) - set(train_feat_cols)
    assert not missing_in_test, f"in train_stack but not test: {missing_in_test}"
    assert not extra_in_test, f"in test but not train_stack: {extra_in_test}"
    print(f"  ✓ {len(train_feat_cols)} feature cols align perfectly")

    # ensure float64 + no NaN/inf
    for df in (train_stack, test_feats):
        for c in df.columns:
            if c in ("UniqueID", "window_label"):
                continue
            df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)

    # ---- Save -----------------------------------------------------------
    train_path = OUT / "multiwindow_train_v2.parquet"
    test_path = OUT / "multiwindow_test_v2.parquet"
    train_stack.to_parquet(train_path)
    test_feats.to_parquet(test_path)
    print(f"\n  → saved {train_path.name}  ({train_path.stat().st_size / 1024**2:.1f} MB)")
    print(f"  → saved {test_path.name}   ({test_path.stat().st_size / 1024**2:.1f} MB)")

    # ---- Meta ----------------------------------------------------------
    meta = {
        "windows": [{"label": l, "cutoff": str(c.date())} for l, c in WINDOWS],
        "per_window_counts": counts,
        "stacked_train_rows": int(len(train_stack)),
        "test_rows": int(len(test_feats)),
        "n_features": len(train_feat_cols),
        "feature_cols_sample_first10": train_feat_cols[:10],
        "feature_cols_sample_last10": train_feat_cols[-10:],
        "added_cutoff_features": ["cutoff_month", "cutoff_year"],
    }
    with open(OUT / "multiwindow_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  → saved multiwindow_meta.json")

    banner("Phase 7 summary")
    print(f"  windows stacked   : 4 ({', '.join(l for l, _ in WINDOWS)})")
    print(f"  total train rows  : {len(train_stack)}  (vs L7's 8,360 → "
          f"{len(train_stack) / 8360:.2f}x)")
    print(f"  total features    : {len(train_feat_cols)}  (was 464 in v2; +"
          f"{len(train_feat_cols) - 464} cutoff features)")
    print(f"  test rows         : {len(test_feats)}")
    print(f"\n  Next: scripts/08_lgbm_multiwindow.py")


if __name__ == "__main__":
    main()
