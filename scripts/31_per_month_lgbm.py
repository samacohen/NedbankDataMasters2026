"""Phase 31 — Q_LGBM: per-month LGBM decomposition.

Trains 3 LGBMs on the multi-window stack (cutoffs 01/04/07 only — 2015_10
has no per-month labels). Each model has a different target:
  Q1 LGBM: predicts m1 (next month after cutoff)
  Q2 LGBM: predicts m2 (2nd month after cutoff)
  Q3 LGBM: predicts m3 (3rd month after cutoff)

Sum of test predictions = Q_LGBM_sum, the per-month-decomposed equivalent
of L14arp.

Sentinel split (LB-like):
  Train: cutoff 01 + 04 (~22.6k rows)
  Val:   cutoff 07 (~11.7k rows). Sum predicted m1+m2+m3, RMSLE vs
         that cutoff's next_3m_txn_count from train labels (which equals
         per-month sum by construction).

Final fit: all 3 cutoffs (~34.3k rows). Multi-seed bag (7 seeds). Predict
test (cutoff 2015-10-31).

Decision gate (printed at end):
  Pearson(Q_LGBM_sum, L14arp) — if > 0.99 → per-month is dead, save quota.
  Pearson(Q_LGBM_sum, E111)   — if > 0.99 → still dead.
  If either is < 0.99 → meaningful decorrelation, proceed to Q_CB/Q_XGB/Q_MLP.

Output
------
artifacts/submissions/L31_q_lgbm__{raw_local,log1p_zindi}.csv
artifacts/models/q_lgbm.json
artifacts/models/q_lgbm_per_month_test_preds.csv  (m1, m2, m3 per customer)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, make_submission, rmsle  # noqa: E402

OUT_FEATURES = ROOT / "artifacts" / "features"
OUT_MODELS = ROOT / "artifacts" / "models"
OUT_SUBS = ROOT / "artifacts" / "submissions"

SEED = 42
MAX_ROUNDS = 12000
EARLY_STOPPING = 250
N_SEEDS_FINAL = 7

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.015,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 30,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "seed": SEED,
}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def banner(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def cached_pred(name: str) -> np.ndarray:
    df = pd.read_csv(OUT_SUBS / f"{name}__raw_local.csv")
    return df["next_3m_txn_count"].to_numpy()


def load_data():
    train_stack = pd.read_parquet(OUT_FEATURES / "multiwindow_train_v2.parquet")
    test_feats = pd.read_parquet(OUT_FEATURES / "multiwindow_test_v2.parquet")
    train_stack["UniqueID"] = train_stack["UniqueID"].astype(str)
    test_feats["UniqueID"] = test_feats["UniqueID"].astype(str)
    for df in (train_stack, test_feats):
        df["cutoff_year"] = df["cutoff_year"].astype(np.int64)
        df["cutoff_month"] = df["cutoff_month"].astype(np.int64)

    # Add arp_pred (matched to each row's cutoff)
    arp = pd.read_parquet(OUT_FEATURES / "arp_features.parquet")
    arp["UniqueID"] = arp["UniqueID"].astype(str)
    train_stack = train_stack.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )
    test_feats = test_feats.merge(
        arp, on=["UniqueID", "cutoff_year", "cutoff_month"], how="left"
    )
    n_miss = train_stack["arp_pred"].isna().sum() + test_feats["arp_pred"].isna().sum()
    if n_miss:
        med = float(arp["arp_pred"].median())
        train_stack["arp_pred"] = train_stack["arp_pred"].fillna(med)
        test_feats["arp_pred"] = test_feats["arp_pred"].fillna(med)

    # Add per-month targets (only for cutoffs 01/04/07 — 2015_10 won't match)
    pmt = pd.read_parquet(OUT_FEATURES / "per_month_targets.parquet")
    pmt["UniqueID"] = pmt["UniqueID"].astype(str)
    train_stack = train_stack.merge(
        pmt[["UniqueID", "cutoff_year", "cutoff_month", "m1", "m2", "m3"]],
        on=["UniqueID", "cutoff_year", "cutoff_month"],
        how="left",
    )

    # Filter to per-month-labelled rows: cutoffs 01/04/07
    has_pm = train_stack["m1"].notna()
    print(f"  total mw_train rows: {len(train_stack)}")
    print(f"  rows with per-month labels (01/04/07): {has_pm.sum()}")
    print(f"  rows dropped (2015_10): {(~has_pm).sum()}")
    train_pm = train_stack[has_pm].copy().reset_index(drop=True)
    for col in ("m1", "m2", "m3"):
        train_pm[col] = train_pm[col].astype(np.int64)

    feature_cols = [
        c for c in train_pm.columns
        if c not in ("UniqueID", "next_3m_txn_count", "window_label",
                     "m1", "m2", "m3")
    ]
    print(f"  features: {len(feature_cols)}")
    assert "arp_pred" in feature_cols

    test_ids = test_feats["UniqueID"].tolist()
    return train_pm, test_feats, feature_cols, test_ids


def train_one_target(
    feature_cols, X_full, y_target, actual_target, X_test, train_idx, val_idx,
    actual_val, label: str,
):
    """Train one of m1/m2/m3 LGBMs. Returns (sentinel_val_rmsle, best_iter,
    bagged_test_pred, bagged_val_pred)."""
    sanitized = [slug(c) for c in feature_cols]

    # log1p target
    y_log = np.log1p(y_target.astype(np.float64))

    dtr = lgb.Dataset(X_full[train_idx], label=y_log[train_idx], feature_name=sanitized)
    dva = lgb.Dataset(X_full[val_idx], label=y_log[val_idx], reference=dtr, feature_name=sanitized)
    sentinel = lgb.train(
        LGBM_PARAMS, dtr,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dva], valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    best_iter = sentinel.best_iteration
    pred_va = np.maximum(np.expm1(np.maximum(sentinel.predict(X_full[val_idx], num_iteration=best_iter), 0.0)), 0.0)
    sentinel_val = rmsle(actual_val, pred_va)
    print(f"    [{label}] sentinel best_iter={best_iter}  val_rmsle={sentinel_val:.5f}")
    fi = sentinel.feature_importance(importance_type="gain")
    arp_pct = fi[sanitized.index("arp_pred")] / fi.sum() * 100
    print(f"    [{label}] arp_pred importance: {arp_pct:.2f}%")

    test_preds = []
    val_preds = []
    for seed in range(N_SEEDS_FINAL):
        params = {
            **LGBM_PARAMS,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
        }
        dfull = lgb.Dataset(X_full, label=y_log, feature_name=sanitized)
        m = lgb.train(params, dfull, num_boost_round=int(best_iter * 1.05))
        pred_va = np.maximum(np.expm1(np.maximum(m.predict(X_full[val_idx]), 0.0)), 0.0)
        pred_te = np.maximum(np.expm1(np.maximum(m.predict(X_test), 0.0)), 0.0)
        val_preds.append(pred_va)
        test_preds.append(pred_te)
    test_avg = np.mean(test_preds, axis=0)
    val_avg = np.mean(val_preds, axis=0)
    val_bag = rmsle(actual_val, val_avg)
    print(f"    [{label}] bagged val rmsle: {val_bag:.5f}  "
          f"test pred mean={test_avg.mean():.2f} std={test_avg.std():.2f}")
    return {
        "best_iter": int(best_iter),
        "sentinel_val_rmsle": float(sentinel_val),
        "bagged_val_rmsle": float(val_bag),
        "test_pred_mean": float(test_avg.mean()),
        "test_pred_max": float(test_avg.max()),
        "arp_importance_pct": float(arp_pct),
    }, test_avg, val_avg


def main() -> None:
    banner("Phase 31 — Q_LGBM per-month decomposition")

    train_pm, test_feats, feature_cols, test_ids = load_data()

    X_full = train_pm[feature_cols].to_numpy(dtype=np.float64)
    X_test = test_feats[feature_cols].to_numpy(dtype=np.float64)
    actual_full_sum = train_pm["next_3m_txn_count"].to_numpy()  # for diagnostics

    # ---- Sentinel split: train on 01/04, val on 07 ----------------------
    is_val = (train_pm["window_label"] == "2015_07").to_numpy()
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    print(f"  sentinel split: train={len(train_idx)} (cutoffs 01+04), "
          f"val={len(val_idx)} (cutoff 07)")

    actual_val_sum = train_pm.iloc[val_idx]["next_3m_txn_count"].to_numpy()
    actual_val_m1 = train_pm.iloc[val_idx]["m1"].to_numpy()
    actual_val_m2 = train_pm.iloc[val_idx]["m2"].to_numpy()
    actual_val_m3 = train_pm.iloc[val_idx]["m3"].to_numpy()

    summary = {"n_features": len(feature_cols)}

    banner("Stage 1 — Q1 (predict m1)")
    info1, test1, val1 = train_one_target(
        feature_cols, X_full,
        train_pm["m1"].to_numpy(), train_pm["m1"].to_numpy(),
        X_test, train_idx, val_idx, actual_val_m1, "m1",
    )
    summary["q1"] = info1

    banner("Stage 2 — Q2 (predict m2)")
    info2, test2, val2 = train_one_target(
        feature_cols, X_full,
        train_pm["m2"].to_numpy(), train_pm["m2"].to_numpy(),
        X_test, train_idx, val_idx, actual_val_m2, "m2",
    )
    summary["q2"] = info2

    banner("Stage 3 — Q3 (predict m3)")
    info3, test3, val3 = train_one_target(
        feature_cols, X_full,
        train_pm["m3"].to_numpy(), train_pm["m3"].to_numpy(),
        X_test, train_idx, val_idx, actual_val_m3, "m3",
    )
    summary["q3"] = info3

    # ---- Sum and evaluate ----
    banner("Sum: Q_LGBM_sum = Q1 + Q2 + Q3")
    test_sum = test1 + test2 + test3
    val_sum = val1 + val2 + val3
    val_sum_rmsle = rmsle(actual_val_sum, val_sum)

    print(f"  sum sentinel val rmsle (vs full 3m sum): {val_sum_rmsle:.5f}")
    print(f"  reference: L14arp sentinel val (2015_10) was 0.38484")
    print(f"  reference: L14 (cached) sentinel val (2015_10) was 0.38460")
    print(f"  test pred sum: min={test_sum.min():.2f} max={test_sum.max():.2f} "
          f"mean={test_sum.mean():.2f} median={np.median(test_sum):.2f}")
    summary["sum_sentinel_val_rmsle"] = float(val_sum_rmsle)
    summary["test_pred_sum_mean"] = float(test_sum.mean())
    summary["test_pred_sum_max"] = float(test_sum.max())

    paths = make_submission(test_ids, test_sum, "L31_q_lgbm")
    pd.DataFrame({
        "UniqueID": test_ids,
        "m1_pred": test1, "m2_pred": test2, "m3_pred": test3,
        "sum_pred": test_sum,
    }).to_csv(OUT_MODELS / "q_lgbm_per_month_test_preds.csv", index=False)

    # ---- Decision gate: decorrelation check ----
    banner("Decision gate — Pearson vs cached models")
    try:
        l14arp = cached_pred("L14arp_lgbm_mw")
        e111 = cached_pred("E111_full_arp")
        e27 = cached_pred("E27_balanced_w_mlp")

        r_l14 = float(np.corrcoef(test_sum, l14arp)[0, 1])
        r_e111 = float(np.corrcoef(test_sum, e111)[0, 1])
        r_e27 = float(np.corrcoef(test_sum, e27)[0, 1])
        print(f"  Q_LGBM_sum  vs  L14arp  : r={r_l14:.5f}")
        print(f"  Q_LGBM_sum  vs  E111    : r={r_e111:.5f}")
        print(f"  Q_LGBM_sum  vs  E27     : r={r_e27:.5f}")

        summary["pearson_vs_l14arp"] = r_l14
        summary["pearson_vs_e111"] = r_e111
        summary["pearson_vs_e27"] = r_e27

        if r_e111 < 0.985:
            print(f"\n  GATE: PASS — significant decorrelation (r_vs_E111={r_e111:.5f}).")
            print(f"  → proceed to Q_CB / Q_XGB / Q_MLP and build E120.")
        elif r_e111 < 0.99:
            print(f"\n  GATE: MARGINAL (r_vs_E111={r_e111:.5f}). Borderline. Could go either way.")
        else:
            print(f"\n  GATE: FAIL — too correlated with E111 (r={r_e111:.5f}).")
            print(f"  → per-month decomposition adds nothing on LGBM. Save quota.")
    except Exception as e:
        print(f"  could not compute correlations: {e}")

    with open(OUT_MODELS / "q_lgbm.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    banner("Phase 31 done")
    print(f"  wrote: {paths['log1p_zindi'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
