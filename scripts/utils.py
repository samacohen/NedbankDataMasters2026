"""Shared utilities for the Nedbank pipeline.

Contains:
  - load_all()              load every parquet/CSV at once
  - rmsle()                 reference RMSLE matching evaluate.py
  - build_synthetic_holdout(txn) build temporal holdout target + lag features
  - make_submission()       dual-format submission generator with assertions
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# Date constants
TRAIN_TARGET_START = pd.Timestamp("2015-11-01")  # Nov 2015 (target window start)
TRAIN_TARGET_END = pd.Timestamp("2016-01-31")    # Jan 2016 (target window end) - we never see this data
HISTORY_END = pd.Timestamp("2015-10-31")          # last available historical date

# Synthetic holdout dates — mirror the test setup exactly:
#   real test:   features <= 2015-10-31, target = Nov 2015 - Jan 2016
#   synth val:   features <= 2015-07-31, target = Aug 2015 - Oct 2015
HOLDOUT_TARGET_START = pd.Timestamp("2015-08-01")
HOLDOUT_TARGET_END = pd.Timestamp("2015-10-31")
HOLDOUT_HISTORY_END = pd.Timestamp("2015-07-31")

SUBMISSION_COLS = ["UniqueID", "next_3m_txn_count"]
EXPECTED_TEST_ROWS = 3584


class DataBundle(TypedDict):
    train: pd.DataFrame
    test: pd.DataFrame
    demo: pd.DataFrame
    fin: pd.DataFrame
    txn: pd.DataFrame


def load_all(root: Path = ROOT) -> DataBundle:
    """Load every input file. Parses all date columns. Returns dict of dataframes."""
    train = pd.read_csv(root / "Train.csv")
    test = pd.read_csv(root / "Test.csv")
    demo = pd.read_parquet(root / "demographics_clean.parquet")
    fin = pd.read_parquet(root / "financials_features.parquet")
    txn = pd.read_parquet(root / "transactions_features.parquet")
    txn["TransactionDate"] = pd.to_datetime(txn["TransactionDate"])
    fin["RunDate"] = pd.to_datetime(fin["RunDate"])
    demo["BirthDate"] = pd.to_datetime(demo["BirthDate"])
    return {"train": train, "test": test, "demo": demo, "fin": fin, "txn": txn}


def rmsle(y_true, y_pred) -> float:
    """RMSLE — matches the reference implementation in evaluate.py."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.any(y_pred < 0):
        raise ValueError("Predictions must be non-negative for RMSLE.")
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def build_synthetic_holdout(
    txn: pd.DataFrame,
    customer_ids: list[str],
) -> pd.DataFrame:
    """Build the synthetic temporal holdout target + matched lag-3m feature.

    Returns one row per customer in `customer_ids` with columns:
      - UniqueID
      - holdout_target           : txn count in Aug-Oct 2015
      - holdout_lag_3m           : txn count in May-Jul 2015
      - holdout_lag_6m           : txn count in Feb-Apr 2015
      - holdout_lag_12m          : txn count in Aug-Oct 2014

    The holdout target window mirrors the real prediction window (3 months).
    The lag features only use data <= HOLDOUT_HISTORY_END (2015-07-31) — no peeking.
    """
    txn = txn[txn["UniqueID"].isin(set(customer_ids))][
        ["UniqueID", "TransactionDate"]
    ]

    out = pd.DataFrame({"UniqueID": list(customer_ids)})

    windows = {
        "holdout_target": (HOLDOUT_TARGET_START, HOLDOUT_TARGET_END),
        "holdout_lag_3m": (pd.Timestamp("2015-05-01"), pd.Timestamp("2015-07-31")),
        "holdout_lag_6m": (pd.Timestamp("2015-02-01"), pd.Timestamp("2015-04-30")),
        "holdout_lag_12m": (pd.Timestamp("2014-08-01"), pd.Timestamp("2014-10-31")),
    }

    for name, (start, end) in windows.items():
        mask = (txn["TransactionDate"] >= start) & (txn["TransactionDate"] <= end)
        cnt = txn.loc[mask].groupby("UniqueID").size().rename(name).reset_index()
        out = out.merge(cnt, on="UniqueID", how="left")
        out[name] = out[name].fillna(0).astype(int)

    return out


def build_real_lag_3m(txn: pd.DataFrame, customer_ids: list[str]) -> pd.DataFrame:
    """Build the real lag-3m feature (Aug-Oct 2015 txn count) for the actual submission.

    This is what we'll predict from for the real Nov 2015 - Jan 2016 target.
    """
    txn = txn[txn["UniqueID"].isin(set(customer_ids))][
        ["UniqueID", "TransactionDate"]
    ]
    start, end = pd.Timestamp("2015-08-01"), pd.Timestamp("2015-10-31")
    mask = (txn["TransactionDate"] >= start) & (txn["TransactionDate"] <= end)
    cnt = txn.loc[mask].groupby("UniqueID").size().rename("real_lag_3m").reset_index()
    out = pd.DataFrame({"UniqueID": list(customer_ids)})
    out = out.merge(cnt, on="UniqueID", how="left")
    out["real_lag_3m"] = out["real_lag_3m"].fillna(0).astype(int)
    return out


def make_submission(
    customer_ids: pd.Series | list[str],
    predictions_raw: np.ndarray | pd.Series,
    name: str,
    out_dir: Path = ROOT / "artifacts" / "submissions",
    test_csv: Path = ROOT / "Test.csv",
) -> dict[str, Path]:
    """Write a submission in BOTH formats with full assertion battery.

    Args:
        customer_ids: array of UniqueIDs aligned with predictions_raw
        predictions_raw: predicted RAW counts (non-negative, will be float)
        name: filename stem (e.g. "B1_global_mean")

    Returns:
        dict with paths to:
          - 'raw_local'  : raw counts (for local evaluate.py)
          - 'log1p_zindi': log1p(predictions) (for Zindi platform upload)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # canonicalise inputs
    customer_ids = pd.Series(customer_ids).astype(str).reset_index(drop=True)
    predictions_raw = np.asarray(predictions_raw, dtype=np.float64)

    # assertions
    assert len(customer_ids) == len(predictions_raw), (
        f"id/pred length mismatch: {len(customer_ids)} vs {len(predictions_raw)}"
    )
    assert not np.isnan(predictions_raw).any(), "NaN in predictions"
    assert (predictions_raw >= 0).all(), (
        f"negative predictions present (min={predictions_raw.min()})"
    )
    assert not customer_ids.duplicated().any(), "duplicate UniqueIDs in submission"

    # cross-check against Test.csv: every test customer must appear, no extras
    test_ids = set(pd.read_csv(test_csv)["UniqueID"])
    sub_ids = set(customer_ids)
    missing = test_ids - sub_ids
    extra = sub_ids - test_ids
    assert not missing, f"{len(missing)} test customers missing from submission"
    assert not extra, f"{len(extra)} extra UniqueIDs in submission (not in Test.csv)"
    assert len(customer_ids) == EXPECTED_TEST_ROWS, (
        f"submission row count {len(customer_ids)} != expected {EXPECTED_TEST_ROWS}"
    )

    # raw format (for local evaluate.py)
    raw_df = pd.DataFrame(
        {"UniqueID": customer_ids, "next_3m_txn_count": predictions_raw}
    )
    raw_path = out_dir / f"{name}__raw_local.csv"
    raw_df.to_csv(raw_path, index=False)

    # log1p format (for Zindi)
    log1p_df = pd.DataFrame(
        {"UniqueID": customer_ids, "next_3m_txn_count": np.log1p(predictions_raw)}
    )
    log1p_path = out_dir / f"{name}__log1p_zindi.csv"
    log1p_df.to_csv(log1p_path, index=False)

    print(f"  ✓ {name}: wrote {raw_path.name} + {log1p_path.name}")
    print(
        f"    pred stats: min={predictions_raw.min():.2f} "
        f"max={predictions_raw.max():.2f} "
        f"mean={predictions_raw.mean():.2f} "
        f"median={np.median(predictions_raw):.2f}"
    )
    return {"raw_local": raw_path, "log1p_zindi": log1p_path}
