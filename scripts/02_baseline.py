"""Phase 2 — Baseline submissions.

Two trivial baselines:
  B1: predict global mean of train target for every test customer
  B2: predict per-customer carry-forward (their Aug-Oct 2015 txn count)

Two evaluation paths:
  (a) synthetic temporal holdout — predicts Aug-Oct 2015 from May-Jul 2015 (all customers)
  (b) direct Train evaluation     — predicts actual target Nov-Jan 2015/16 from Aug-Oct 2015

Outputs:
  artifacts/submissions/B1_global_mean__raw_local.csv     (raw counts for evaluate.py)
  artifacts/submissions/B1_global_mean__log1p_zindi.csv   (log1p for Zindi upload)
  artifacts/submissions/B2_carry_forward__raw_local.csv
  artifacts/submissions/B2_carry_forward__log1p_zindi.csv
  artifacts/eda/holdout_features.parquet                   (synthetic holdout used downstream)

Run from project root:
  python scripts/02_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ROOT,
    build_real_lag_3m,
    build_synthetic_holdout,
    load_all,
    make_submission,
    rmsle,
)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def main() -> None:
    banner("Phase 2: Baseline submissions")

    # --- Load -------------------------------------------------------------
    data = load_all()
    train, test, txn = data["train"], data["test"], data["txn"]
    print(f"  train={len(train)}  test={len(test)}  txn={len(txn):,}")

    train_ids = train["UniqueID"].tolist()
    test_ids = test["UniqueID"].tolist()
    all_ids = train_ids + test_ids

    # --- Synthetic temporal holdout for ALL customers --------------------
    banner("P2-02: build synthetic temporal holdout")
    holdout = build_synthetic_holdout(txn, all_ids)
    holdout_path = ROOT / "artifacts" / "eda" / "holdout_features.parquet"
    holdout.to_parquet(holdout_path)
    print(f"  built holdout for {len(holdout)} customers")
    print(f"  holdout target stats (Aug-Oct 2015 txn count):")
    desc = holdout["holdout_target"].describe()
    for k, v in desc.items():
        print(f"    {k:8s}: {v:.2f}")
    print(f"  → saved {holdout_path}")

    # quick sanity: synthetic target distribution vs actual train target
    train_with_holdout = train.merge(holdout, on="UniqueID")
    print("\n  sanity: actual target (Nov-Jan) vs synthetic target (Aug-Oct) on train:")
    print(
        f"    actual    mean={train_with_holdout['next_3m_txn_count'].mean():7.2f} "
        f"median={train_with_holdout['next_3m_txn_count'].median():7.2f}"
    )
    print(
        f"    synthetic mean={train_with_holdout['holdout_target'].mean():7.2f} "
        f"median={train_with_holdout['holdout_target'].median():7.2f}"
    )
    correlation = train_with_holdout["next_3m_txn_count"].corr(
        train_with_holdout["holdout_target"]
    )
    log_correlation = (
        np.log1p(train_with_holdout["next_3m_txn_count"]).corr(
            np.log1p(train_with_holdout["holdout_target"])
        )
    )
    print(f"    pearson(actual, synthetic) = {correlation:.4f}")
    print(f"    pearson(log1p actual, log1p synthetic) = {log_correlation:.4f}")
    print("    → if these are close to 1, synthetic holdout is a faithful proxy")

    # --- Real lag-3m feature for the actual submission --------------------
    real_lag = build_real_lag_3m(txn, all_ids)
    print(f"\n  real lag-3m (Aug-Oct 2015 txn count) computed for {len(real_lag)} customers")

    # --- B1: global mean baseline ----------------------------------------
    banner("P2-03: Baseline B1 — global mean of train target")
    global_mean = train["next_3m_txn_count"].mean()
    print(f"  global mean of train target: {global_mean:.2f}")

    # local val: predict global mean for synthetic Aug-Oct 2015 target
    train_holdout = holdout[holdout["UniqueID"].isin(train_ids)].copy()
    train_holdout = train_holdout.merge(train, on="UniqueID")
    b1_pred_train_holdout = np.full(len(train_holdout), global_mean)
    b1_rmsle_holdout = rmsle(train_holdout["holdout_target"], b1_pred_train_holdout)
    b1_rmsle_train_actual = rmsle(train["next_3m_txn_count"], np.full(len(train), global_mean))
    print(f"  RMSLE on synthetic holdout (train customers, Aug-Oct target): {b1_rmsle_holdout:.4f}")
    print(f"  RMSLE on actual train target (Nov-Jan):                       {b1_rmsle_train_actual:.4f}")

    # submission for test
    test_real_lag = real_lag[real_lag["UniqueID"].isin(test_ids)]
    test_real_lag = pd.DataFrame({"UniqueID": test_ids}).merge(test_real_lag, on="UniqueID")
    b1_test_pred = np.full(len(test_ids), global_mean)
    b1_paths = make_submission(test_ids, b1_test_pred, "B1_global_mean")

    # --- B2: per-customer carry-forward (lag-3m) -------------------------
    banner("P2-03: Baseline B2 — per-customer carry-forward (lag-3m txn count)")
    # local val: predict synthetic_lag_3m (May-Jul 2015) for synthetic_target (Aug-Oct 2015)
    b2_pred_synth = train_holdout["holdout_lag_3m"].to_numpy(dtype=np.float64)
    b2_rmsle_holdout = rmsle(train_holdout["holdout_target"], b2_pred_synth)

    # local val: predict real_lag_3m (Aug-Oct 2015) for actual train target (Nov-Jan)
    train_with_real_lag = train.merge(real_lag, on="UniqueID")
    b2_pred_train_actual = train_with_real_lag["real_lag_3m"].to_numpy(dtype=np.float64)
    b2_rmsle_train_actual = rmsle(train_with_real_lag["next_3m_txn_count"], b2_pred_train_actual)

    print(f"  RMSLE on synthetic holdout (predict May-Jul → Aug-Oct):  {b2_rmsle_holdout:.4f}")
    print(f"  RMSLE on actual train target (predict Aug-Oct → Nov-Jan): {b2_rmsle_train_actual:.4f}")

    # submission for test: predict each test customer's Aug-Oct 2015 count
    b2_test_pred = test_real_lag["real_lag_3m"].to_numpy(dtype=np.float64)
    print(
        f"  test pred stats: min={b2_test_pred.min():.0f} max={b2_test_pred.max():.0f} "
        f"mean={b2_test_pred.mean():.2f} median={np.median(b2_test_pred):.0f}"
    )
    b2_paths = make_submission(test_ids, b2_test_pred, "B2_carry_forward")

    # --- Round-trip sanity: validate submissions with evaluate.py contract -
    banner("P2 sanity: dual-format submission validation")
    # The evaluate.py script reads the raw-format CSV and applies log1p itself.
    # Simulate this by reading the raw CSV back in and recomputing RMSLE.
    raw_df = pd.read_csv(b2_paths["raw_local"])
    pred_aligned = (
        raw_df.set_index("UniqueID").reindex(test_ids)["next_3m_txn_count"].to_numpy()
    )
    print(f"  B2 raw-format CSV rows: {len(raw_df)} (expect 3584)")
    print(f"  B2 pred order matches Test.csv order: {(pred_aligned == b2_test_pred).all()}")

    # The Zindi format CSV: simulate Zindi's scoring, which is RMSE on (submitted, log1p(true)).
    # On Zindi: score = sqrt(mean((submitted - log1p(true_test))**2))
    log1p_df = pd.read_csv(b2_paths["log1p_zindi"])
    print(f"  B2 log1p-format CSV rows: {len(log1p_df)} (expect 3584)")
    print(
        f"  B2 log1p submission stats: "
        f"min={log1p_df['next_3m_txn_count'].min():.4f} "
        f"max={log1p_df['next_3m_txn_count'].max():.4f} "
        f"mean={log1p_df['next_3m_txn_count'].mean():.4f}"
    )

    # --- Summary table ---------------------------------------------------
    banner("P2 summary")
    summary = pd.DataFrame(
        [
            {
                "baseline": "B1 global mean",
                "rmsle_synthetic_holdout": b1_rmsle_holdout,
                "rmsle_train_actual": b1_rmsle_train_actual,
            },
            {
                "baseline": "B2 carry-forward",
                "rmsle_synthetic_holdout": b2_rmsle_holdout,
                "rmsle_train_actual": b2_rmsle_train_actual,
            },
        ]
    )
    print(summary.to_string(index=False))

    summary_path = ROOT / "artifacts" / "models" / "baseline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(
            {
                "B1_global_mean": {
                    "rmsle_synthetic_holdout": b1_rmsle_holdout,
                    "rmsle_train_actual": b1_rmsle_train_actual,
                    "global_mean": global_mean,
                },
                "B2_carry_forward": {
                    "rmsle_synthetic_holdout": b2_rmsle_holdout,
                    "rmsle_train_actual": b2_rmsle_train_actual,
                    "test_pred_mean": float(b2_test_pred.mean()),
                    "test_pred_median": float(np.median(b2_test_pred)),
                },
                "synthetic_holdout_correlation_with_actual": {
                    "pearson": float(correlation),
                    "log_pearson": float(log_correlation),
                },
            },
            f,
            indent=2,
        )
    print(f"\n  → saved {summary_path}")
    print("\nNext step: Sam manually uploads:")
    for path in [b1_paths["log1p_zindi"], b2_paths["log1p_zindi"]]:
        print(f"  → {path.relative_to(ROOT)}  to  https://zindi.africa/competitions/...")
    print("\nBoth files are in Zindi format (log1p-transformed). Submit B2 first - it should be far stronger.")


if __name__ == "__main__":
    main()
