"""Phase 30 — Per-month targets at cutoffs 2015-01/04/07.

For each (UniqueID, cutoff) pair, compute monthly txn counts for each of
the 3 months following the cutoff:
  m1 = txn count in cutoff_month + 1
  m2 = txn count in cutoff_month + 2
  m3 = txn count in cutoff_month + 3

Cutoff 2015-01-31: m1=Feb, m2=Mar, m3=Apr 2015
Cutoff 2015-04-30: m1=May, m2=Jun, m3=Jul 2015
Cutoff 2015-07-31: m1=Aug, m2=Sep, m3=Oct 2015

Cutoff 2015-10-31 cannot be done — Nov/Dec 2015 + Jan 2016 raw txn data
is not available (target window for the actual competition).

Sanity check: m1+m2+m3 should equal next_3m_txn_count for each row in
multiwindow_train_v2.parquet at these 3 cutoffs.

Output
------
artifacts/features/per_month_targets.parquet
  cols: UniqueID, cutoff_year, cutoff_month, m1, m2, m3
  rows: customers × 3 cutoffs (~34k rows depending on filter)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"

CUTOFFS = [
    pd.Timestamp("2015-01-31"),
    pd.Timestamp("2015-04-30"),
    pd.Timestamp("2015-07-31"),
]


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def month_window(cutoff: pd.Timestamp, k: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return [start, end] dates for the kth month after cutoff (k=1,2,3)."""
    start_period = cutoff.to_period("M") + k
    start = start_period.start_time
    end = start_period.end_time.normalize()
    return start, end


def main() -> None:
    banner("Phase 30 — per-month targets (cutoffs 01/04/07)")

    data = load_all()
    txn = data["txn"].copy()
    txn["UniqueID"] = txn["UniqueID"].astype(str)

    train_ids = data["train"]["UniqueID"].astype(str).tolist()
    test_ids = data["test"]["UniqueID"].astype(str).tolist()
    all_ids = train_ids + test_ids
    print(f"  customers: {len(all_ids)} (train={len(train_ids)}, test={len(test_ids)})")
    print(f"  raw txn rows: {len(txn)}")
    print(f"  raw txn date range: {txn['TransactionDate'].min().date()} → {txn['TransactionDate'].max().date()}")

    rows = []
    for cutoff in CUTOFFS:
        banner(f"Cutoff {cutoff.date()}")
        chunk_rows = {"UniqueID": all_ids}
        chunk_rows["cutoff_year"] = [cutoff.year] * len(all_ids)
        chunk_rows["cutoff_month"] = [cutoff.month] * len(all_ids)

        for k in (1, 2, 3):
            start, end = month_window(cutoff, k)
            mask = (txn["TransactionDate"] >= start) & (txn["TransactionDate"] <= end)
            cnt = txn.loc[mask].groupby("UniqueID").size()
            cnt = cnt.reindex(all_ids, fill_value=0).astype(np.int64)
            chunk_rows[f"m{k}"] = cnt.to_numpy()
            print(f"  m{k}: {start.date()} → {end.date()}   "
                  f"mean={cnt.mean():.2f}  median={cnt.median():.0f}  "
                  f"max={cnt.max()}  zero_frac={(cnt==0).mean()*100:.1f}%")

        df = pd.DataFrame(chunk_rows)
        df["sum_3m"] = df["m1"] + df["m2"] + df["m3"]
        rows.append(df)

    out = pd.concat(rows, ignore_index=True)
    out["UniqueID"] = out["UniqueID"].astype(str)
    out["cutoff_year"] = out["cutoff_year"].astype(np.int64)
    out["cutoff_month"] = out["cutoff_month"].astype(np.int64)

    # ---- Sanity vs multiwindow_train_v2 ----
    banner("Sanity — verify sum_3m matches multiwindow_train_v2.next_3m_txn_count")
    mw = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")[
        ["UniqueID", "cutoff_year", "cutoff_month", "next_3m_txn_count", "window_label"]
    ].copy()
    mw["UniqueID"] = mw["UniqueID"].astype(str)
    mw["cutoff_year"] = mw["cutoff_year"].astype(np.int64)
    mw["cutoff_month"] = mw["cutoff_month"].astype(np.int64)

    chk = mw.merge(
        out[["UniqueID", "cutoff_year", "cutoff_month", "sum_3m"]],
        on=["UniqueID", "cutoff_year", "cutoff_month"],
        how="inner",
    )
    chk_non10 = chk[chk["window_label"] != "2015_10"]
    diff = chk_non10["sum_3m"].astype(int) - chk_non10["next_3m_txn_count"].astype(int)
    n_match = (diff == 0).sum()
    n_total = len(chk_non10)
    print(f"  windows 01/04/07: {n_total} rows, {n_match} match exactly "
          f"({n_match/n_total*100:.2f}%)")
    if n_match != n_total:
        print(f"  WARN: {n_total - n_match} rows mismatch")
        print(f"  diff stats: mean={diff.mean():.3f} std={diff.std():.3f} "
              f"min={diff.min()} max={diff.max()}")
        # Show a sample
        bad = chk_non10[diff != 0].head(10)
        print(f"  sample mismatches:\n{bad[['UniqueID','cutoff_month','sum_3m','next_3m_txn_count']]}")

    out_path = OUT_FEATURES / "per_month_targets.parquet"
    out.to_parquet(out_path, index=False)

    banner("Phase 30 summary")
    print(f"  rows written: {len(out)} (customers × 3 cutoffs)")
    print(f"  cols: {list(out.columns)}")
    print(f"  output: {out_path.relative_to(ROOT)}")
    print(f"  per-month means across all rows:")
    print(f"    m1: {out['m1'].mean():.2f}  m2: {out['m2'].mean():.2f}  "
          f"m3: {out['m3'].mean():.2f}")


if __name__ == "__main__":
    main()
