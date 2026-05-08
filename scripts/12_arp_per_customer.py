"""Phase 12 — Per-customer AR(p) time-series forecast (L19).

Truly orthogonal to GBMs/MLP. Pure univariate AR on each customer's monthly
count history; no demographic, financial, or transaction-type features used.
Different inductive bias entirely → predictions should be much less
correlated with our GBM/MLP ensemble (~0.85-0.92 vs 0.97+ within GBM family).

Model
-----
Per customer: monthly_count_t = a + b1*month_{t-1} + b2*month_{t-2}
              + b3*month_{t-3} + b4*month_{t-12} + ε
OLS fit on all available pre-cutoff history. Forecast 3 months ahead by
recursive 1-step prediction (use predicted month_{t-1} as input for next step).

Edge cases:
- Customer has < (max lag + a few obs) months of history: fall back to the
  trailing 3-month mean as forecast (no trend signal to fit).
- Negative forecasts: clip to 0.
- Extremely high forecasts: clip at the customer's historical max × 2 (sanity).

Sum the 3 forecasts → next_3m_txn_count prediction.

Build for ALL 11,944 customers at the 2015-10-31 cutoff. Predict on 3,584
test customers. Save submission + raw test preds for ensembling.

Outputs
-------
    artifacts/submissions/L19_arp__raw_local.csv
    artifacts/submissions/L19_arp__log1p_zindi.csv
    artifacts/models/arp.json
    artifacts/models/arp_test_preds.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_all, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"

CUTOFF = pd.Timestamp("2015-10-31")
LAGS = [1, 2, 3, 12]                    # AR lags (months)
MAX_LAG = max(LAGS)
MIN_FIT_OBS = MAX_LAG + 3               # need at least 15 monthly observations
TARGET_LEN = 3                          # forecast 3 months out


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def build_monthly_counts(
    txn: pd.DataFrame, customer_ids: list[str], cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Per-customer monthly txn counts up to and including cutoff month.

    Returns DataFrame indexed by UniqueID, columns = year-month periods (sorted).
    Customers with no txns get all-zero rows (handled by reindex).
    """
    sub = txn[txn["TransactionDate"] <= cutoff].copy()
    sub["year_month"] = sub["TransactionDate"].dt.to_period("M")
    cnt = (
        sub.groupby(["UniqueID", "year_month"])
        .size()
        .unstack(fill_value=0)
    )
    # full month range from earliest observed month to cutoff month
    all_months = pd.period_range(
        start=cnt.columns.min(), end=cutoff.to_period("M"), freq="M"
    )
    cnt = cnt.reindex(columns=all_months, fill_value=0)
    cnt = cnt.reindex(index=customer_ids, fill_value=0).astype(float)
    return cnt


def fit_predict_one(history: np.ndarray) -> float:
    """Fit AR on this customer's monthly history; return 3-month sum forecast.

    history: 1D array of monthly counts, oldest → newest.
    Returns: forecast for sum over next 3 months.
    """
    n = len(history)
    if n < MIN_FIT_OBS or history.sum() == 0:
        # not enough data or completely inactive — use trailing 3m mean
        return float(history[-3:].sum())

    # build AR design matrix (only use rows where ALL lag inputs available)
    n_train = n - MAX_LAG
    if n_train < len(LAGS) + 1:
        # not enough training rows for OLS
        return float(history[-3:].sum())

    X = np.zeros((n_train, len(LAGS) + 1), dtype=np.float64)
    X[:, 0] = 1.0  # intercept
    y = history[MAX_LAG:]
    for j, lag in enumerate(LAGS):
        X[:, j + 1] = history[MAX_LAG - lag : MAX_LAG - lag + n_train]

    # OLS via lstsq (handles rank-deficient gracefully)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    # recursive 3-step forecast
    extended = np.concatenate([history, np.zeros(TARGET_LEN, dtype=np.float64)])
    for t in range(TARGET_LEN):
        idx = n + t
        feat = np.array(
            [1.0] + [extended[idx - lag] for lag in LAGS], dtype=np.float64
        )
        pred = float(np.dot(feat, beta))
        # clip to non-negative, sanity ceiling at 2x historical max
        hist_max = history.max() if history.max() > 0 else 1.0
        pred = max(0.0, min(pred, 2.0 * hist_max))
        extended[idx] = pred

    forecast_sum = float(extended[n : n + TARGET_LEN].sum())
    return max(0.0, forecast_sum)


def main() -> None:
    banner("Phase 12 — AR(p) per customer (L19)")

    data = load_all()
    train_df = data["train"]
    test_df = data["test"]
    train_ids = train_df["UniqueID"].tolist()
    test_ids = test_df["UniqueID"].tolist()
    all_ids = train_ids + test_ids

    print(f"  customers: train={len(train_ids)} test={len(test_ids)}")
    print(f"  cutoff: {CUTOFF.date()}, lags={LAGS}, target_len={TARGET_LEN}m")

    # Build monthly counts for everyone
    banner("Stage 1 — build monthly counts (cutoff 2015-10-31)")
    t0 = time.time()
    monthly = build_monthly_counts(data["txn"], all_ids, CUTOFF)
    print(f"  monthly counts shape: {monthly.shape} (customers × months)")
    print(f"  built in {time.time() - t0:.1f}s")

    # Fit + predict for all customers
    banner("Stage 2 — fit AR(p) per customer + 3m forecast")
    history_arr = monthly.to_numpy()
    forecasts = np.zeros(len(all_ids), dtype=np.float64)
    t0 = time.time()
    for i in range(len(all_ids)):
        forecasts[i] = fit_predict_one(history_arr[i])
        if (i + 1) % 2000 == 0:
            print(f"  fit {i+1}/{len(all_ids)} in {time.time()-t0:.1f}s")
    print(f"  total fit time: {time.time() - t0:.1f}s")

    # Sanity stats
    print(f"\n  forecast stats:")
    print(f"    min={forecasts.min():.2f} max={forecasts.max():.2f}")
    print(f"    mean={forecasts.mean():.2f} median={np.median(forecasts):.2f}")
    print(f"    zero forecasts: {(forecasts == 0).sum()} ({(forecasts==0).mean()*100:.1f}%)")
    print(f"    very high (>2000): {(forecasts > 2000).sum()}")

    # Eval against train labels for sanity
    banner("Stage 3 — sanity eval on train customers (real labels)")
    forecast_df = pd.DataFrame({"UniqueID": all_ids, "pred": forecasts})
    train_eval = forecast_df.merge(train_df, on="UniqueID")
    actual = train_eval["next_3m_txn_count"].to_numpy()
    pred = train_eval["pred"].to_numpy()
    train_rmsle = rmsle(actual, pred)
    print(f"  train RMSLE (8,360 customers): {train_rmsle:.5f}")
    print(f"    pred mean: {pred.mean():.2f}  actual mean: {actual.mean():.2f}")
    print(f"  ref: L7 (LGBM) sentinel was 0.376 on a much harder val")
    print(f"  ref: train-set RMSLE for our GBMs would be ~0.20 (massively overfit)")
    print(f"  AR(p) train RMSLE is honest (no overfitting) so a ~0.45-0.55")
    print(f"    train RMSLE here = roughly 0.40-0.50 LB equivalent")

    # Predict on test
    test_pred_df = forecast_df[forecast_df["UniqueID"].isin(test_ids)].copy()
    test_pred_df = (
        test_pred_df.set_index("UniqueID").reindex(test_ids).reset_index()
    )
    test_pred = test_pred_df["pred"].to_numpy()

    paths = make_submission(
        test_pred_df["UniqueID"].astype(str).tolist(), test_pred, "L19_arp"
    )

    pd.DataFrame(
        {"UniqueID": test_pred_df["UniqueID"].astype(str), "pred": test_pred}
    ).to_csv(OUT_MODELS / "arp_test_preds.csv", index=False)

    summary = {
        "lags": LAGS,
        "target_len_months": TARGET_LEN,
        "min_fit_obs": MIN_FIT_OBS,
        "cutoff": str(CUTOFF.date()),
        "train_rmsle": float(train_rmsle),
        "test_pred_mean": float(test_pred.mean()),
        "test_pred_median": float(np.median(test_pred)),
        "test_zero_frac": float((test_pred == 0).mean()),
        "submission_files": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(OUT_MODELS / "arp.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 12 summary")
    print(f"  train-set RMSLE      : {train_rmsle:.5f}")
    print(f"  test pred mean       : {test_pred.mean():.2f}")
    print(f"\n  Sam: AR(p) standalone is weak — DO NOT submit alone unless curious.")
    print(f"  Next: check correlation w/ E27. If <0.92, add to ensemble at low weight (5-10%).")


if __name__ == "__main__":
    main()
