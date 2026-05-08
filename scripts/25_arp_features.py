"""Phase 25 — AR(p) prediction as a FEATURE, computed at 4 cutoffs.

Background
----------
L19 was AR(p)-as-standalone-model (RMSLE 0.636 on train, dead end as standalone).
This script repurposes the same per-customer AR(p) forecast as ONE FEATURE,
computed at each of the 4 multi-window cutoffs:

  2015-01-31, 2015-04-30, 2015-07-31, 2015-10-31

For each (UniqueID, cutoff) pair we fit OLS lags=[1,2,3,12] on monthly
counts up to and including the cutoff month, then 3-step recursive forecast
the next 3 months. The sum is `arp_pred` for that pair.

Why this might work where L19/E30 failed
----------------------------------------
- As a feature, the bias of AR(p) (its 0.636 standalone RMSLE) doesn't add
  to the ensemble — the GBM uses it only where splits help.
- The AR(p) signal is recursive temporal extrapolation; tree ensembles
  cannot construct that internally from snapshot lag features alone.
- Worst case: GBMs ignore the feature → identical to E27.

Output
------
artifacts/features/arp_features.parquet
  columns: UniqueID, cutoff_year, cutoff_month, arp_pred
  rows: 11944 customers × 4 cutoffs = 47,776
"""

from __future__ import annotations

import sys
import time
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
    pd.Timestamp("2015-10-31"),
]
LAGS = [1, 2, 3, 12]
MAX_LAG = max(LAGS)
MIN_FIT_OBS = MAX_LAG + 3
TARGET_LEN = 3


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def build_monthly_counts(
    txn: pd.DataFrame, customer_ids: list[str], cutoff: pd.Timestamp
) -> np.ndarray:
    """Per-customer monthly txn counts up to and including cutoff month.
    Returns an array of shape (n_customers, n_months) ordered by customer_ids.
    """
    sub = txn[txn["TransactionDate"] <= cutoff].copy()
    sub["year_month"] = sub["TransactionDate"].dt.to_period("M")
    cnt = (
        sub.groupby(["UniqueID", "year_month"]).size().unstack(fill_value=0)
    )
    if len(cnt.columns) == 0:
        return np.zeros((len(customer_ids), 1), dtype=np.float64)
    all_months = pd.period_range(
        start=cnt.columns.min(), end=cutoff.to_period("M"), freq="M"
    )
    cnt = cnt.reindex(columns=all_months, fill_value=0)
    cnt = cnt.reindex(index=customer_ids, fill_value=0).astype(float)
    return cnt.to_numpy()


def fit_predict_one(history: np.ndarray) -> float:
    n = len(history)
    if n < MIN_FIT_OBS or history.sum() == 0:
        return float(history[-3:].sum())
    n_train = n - MAX_LAG
    if n_train < len(LAGS) + 1:
        return float(history[-3:].sum())

    X = np.zeros((n_train, len(LAGS) + 1), dtype=np.float64)
    X[:, 0] = 1.0
    y = history[MAX_LAG:]
    for j, lag in enumerate(LAGS):
        X[:, j + 1] = history[MAX_LAG - lag : MAX_LAG - lag + n_train]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    extended = np.concatenate([history, np.zeros(TARGET_LEN, dtype=np.float64)])
    for t in range(TARGET_LEN):
        idx = n + t
        feat = np.array(
            [1.0] + [extended[idx - lag] for lag in LAGS], dtype=np.float64
        )
        pred = float(np.dot(feat, beta))
        hist_max = history.max() if history.max() > 0 else 1.0
        pred = max(0.0, min(pred, 2.0 * hist_max))
        extended[idx] = pred
    forecast_sum = float(extended[n : n + TARGET_LEN].sum())
    return max(0.0, forecast_sum)


def main() -> None:
    banner("Phase 25 — AR(p) features at 4 cutoffs")

    data = load_all()
    train_ids = data["train"]["UniqueID"].astype(str).tolist()
    test_ids = data["test"]["UniqueID"].astype(str).tolist()
    all_ids = train_ids + test_ids
    txn = data["txn"]
    txn["UniqueID"] = txn["UniqueID"].astype(str)
    print(f"  customers: {len(all_ids)} (train={len(train_ids)}, test={len(test_ids)})")
    print(f"  cutoffs: {[str(c.date()) for c in CUTOFFS]}")
    print(f"  lags: {LAGS}, target_len={TARGET_LEN}m")

    rows = []
    for cutoff in CUTOFFS:
        banner(f"Cutoff {cutoff.date()}")
        t0 = time.time()
        monthly = build_monthly_counts(txn, all_ids, cutoff)
        print(f"  monthly shape: {monthly.shape} (built in {time.time()-t0:.1f}s)")

        t0 = time.time()
        forecasts = np.zeros(len(all_ids), dtype=np.float64)
        for i in range(len(all_ids)):
            forecasts[i] = fit_predict_one(monthly[i])
        print(
            f"  forecast: min={forecasts.min():.2f} max={forecasts.max():.2f} "
            f"mean={forecasts.mean():.2f} median={np.median(forecasts):.2f} "
            f"(fit in {time.time()-t0:.1f}s)"
        )

        df = pd.DataFrame({
            "UniqueID": all_ids,
            "cutoff_year": cutoff.year,
            "cutoff_month": cutoff.month,
            "arp_pred": forecasts,
        })
        rows.append(df)

    out = pd.concat(rows, ignore_index=True)
    out["UniqueID"] = out["UniqueID"].astype(str)
    out["cutoff_year"] = out["cutoff_year"].astype(np.int64)
    out["cutoff_month"] = out["cutoff_month"].astype(np.int64)
    out_path = OUT_FEATURES / "arp_features.parquet"
    out.to_parquet(out_path, index=False)

    banner("Phase 25 summary")
    print(f"  rows: {len(out)} ({len(all_ids)} customers × {len(CUTOFFS)} cutoffs)")
    print(f"  cols: {list(out.columns)}")
    print(f"  written: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
