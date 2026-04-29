# Nedbank Transaction Volume Forecasting Challenge — Project Guide

This is a Zindi competition. Predict `next_3m_txn_count` (Nov 2015 – Jan 2016) for 3,584 held-out customers using ~34 months of transaction history + financials + demographics. Metric: **RMSLE**. Comp closes **2026-05-03**. Top 25 → finale invite (9 May, JHB). Top 50 → 48-hr code review.

**Sam's current public LB best: 0.3833 (E4 ensemble) — rank 55 (was 137 yesterday).** Top 25 cutoff is **0.379**. Gap: **0.0043**.

---

## Critical rules — apply to ALL pipeline code

1. **DROP IDENTIFIERS BEFORE MODELING.** UniqueID, AccountID, BirthDate, raw timestamps. Use `df = df.drop(columns=[...])` (NOT `df.drop(...)` — silent no-op). Assert no string/object cols remain.

2. **SUBMISSION FORMAT — TWO PATHS:**
   - **Zindi platform:** submit `np.log1p(predictions)` (Zindi applies RMSE on what you give them).
   - **Local `evaluate.py`:** submit raw counts (script applies `log1p` itself).
   - `scripts/utils.py:make_submission()` produces both formats with assertions.

3. **NO LEAKAGE.** No transaction or financials row dated ≥ 2015-11-01 may appear in features. Verified clean.

4. **VALIDATION RESPECTS FEATURE-CUTOFF.** Synthetic holdout target = Aug-Oct 2015, features ≤ Jul 2015.

5. **REPRODUCIBILITY.** All seeds = 42 (or seed-bagged with seed=0..N).

---

## Project structure

```
nedbank/
├── .planning/                      # GSD planning docs (PROJECT.md, ROADMAP.md, STATE.md)
├── scripts/
│   ├── utils.py                    # load_all, rmsle, build_synthetic_holdout, make_submission
│   ├── 01_eda.py                   # Phase 1 EDA
│   ├── 02_baseline.py              # Phase 2 baselines (B1, B2)
│   ├── 03_features.py              # Phase 3 v1 feature build (397 features)
│   ├── 03b_prune.py                # multicollinearity pruning (363 kept)
│   ├── 03c_enrich_features.py      # v2 enrichment (+66, batch+weekly+reversal+activity)
│   ├── 03d_enrich_v3.py            # v3 enrichment (+54, shape+dow+dom+streaks+3-way INT) — LIKELY NOISE, see below
│   ├── 04_lasso.py                 # broken Lasso (feature blowup) — superseded
│   ├── 04_lasso_v2.py              # winsorized Lasso — val 0.560, ceiling for linear
│   ├── 04b_lightgbm.py             # baseline LGBM (L2, sentinel val 0.389)
│   ├── 04c_lgbm_tune.py            # hyperparam sweep — found slow_lr_smaller config best
│   ├── 04d_lgbm_topk.py            # top-K=300 (worse on LB than full features — confirms more features > fewer)
│   ├── 04e_lgbm_kfold.py           # 5-fold CV (worse on LB than multi-seed full-train)
│   ├── 04f_target_encoding.py      # target enc (no improvement)
│   ├── 04g_lgbm_v2.py              # L7: LGBM on v2 features, multi-seed full-train (LB 0.3875)
│   ├── 04h_catboost.py             # L8: CatBoost on v2 (sentinel val 0.382)
│   ├── 04i_tweedie_lgbm.py         # L9: Tweedie LGBM (sentinel val 0.394 — weak standalone)
│   ├── 04j_xgboost.py              # L10: XGBoost on v2 (sentinel val 0.378)
│   ├── 04k_lgbm_v3.py              # KILLED (slow, v3 features hurt)
│   ├── 04l_catboost_v3.py          # CB on v3 (sentinel val 0.384, +0.002 vs v2)
│   ├── 04m_xgboost_v3.py           # XGB on v3 (sentinel val 0.381, +0.003 vs v2) — was finishing when context cleared
│   ├── 05_ensemble.py              # initial ensemble (Lasso × LGBM)
│   ├── 05_ensemble_v2.py           # E1, E2, E3 (3-model)
│   ├── 05_ensemble_v3.py           # E4, E5, E6, E7 (4-model)
│   └── 06_stacking.py              # Ridge meta on 5-fold OOF — ties simple averaging
├── notebooks/                      # empty so far; final reproducibility nb goes here
├── artifacts/
│   ├── eda/                        # all log files + plots + holdout_features.parquet
│   ├── features/                   # synthetic_features_v{1,2,3}.parquet, real_features_v{1,2,3}.parquet, *_pruned
│   ├── models/                     # lasso_*, lgbm_*, catboost_*, xgboost_*, stacking_*, ensemble_* JSON + OOF csv
│   └── submissions/                # all submission CSVs (raw + log1p formats)
├── *.parquet, *.zip                # competition data (gitignored)
├── Train.csv, Test.csv             # labels/IDs
└── evaluate.py                     # provided local scorer
```

---

## Submission history (LB scores)

| ID | What | Public LB | Notes |
|----|------|-----------|-------|
| B1 | global mean (144.97) | 1.3902 | sanity baseline |
| B2 | per-customer carry-forward (lag-3m) | 0.5032 | floor — must beat |
| L1 | Lasso v1 | catastrophic blowup | pred max 2.4M, killed |
| L1b | Lasso v2 (winsorized + RobustScaler) | not submitted | val 0.56, linear ceiling |
| L2/L3 | tuned LGBM (slow_lr_smaller, multi-seed, 397 features) | 0.398 | first real submission |
| L4 | top-K=300 (single seed) | worse than L3 | feature pruning HURT LB |
| L5 | 5-fold CV LGBM (top-K=300) | worse than L3 | fold-averaging HURT LB |
| L6 | target encoding (5-fold OOF) | not submitted (val 0.381) | no improvement signal |
| **L7** | **LGBM v2 (463 features, multi-seed)** | **0.3875** | −0.011 vs L3 — v2 features paid off |
| L8 | CatBoost v2 | not submitted alone | sentinel 0.382 (used in ensembles) |
| L10 | XGBoost v2 | not submitted alone | sentinel 0.378 (used in ensembles) |
| **E1** | avg(L7, L8) | 0.3837 | first ensemble win |
| **E4** | avg(L7, L8, L10) | **0.3833** | **CURRENT BEST** |
| E7 | weighted (0.4·L7 + 0.25·L8 + 0.25·L10 + 0.1·L9) | 0.3839 | |
| E8 | Ridge meta-stacked | not submitted | OOF 0.376, ties simple avg — would be ~0.385 |
| L11/L12/L13 | v3 versions | not submitted | v3 features hurt — see below |

**Sam needs to register at `register.data.challenge.nedbank.co.za` before deadline (separate from Zindi).** Confirm done.

---

## Key strategic findings (battle-tested learnings)

1. **More features > fewer.** Top-K pruning to 300 hurt LB even though val improved. The single-split val signal is misleading; it overfits to the 80/20 split through repeated tuning.

2. **More training data > better val.** L5 (5-fold CV with 6,688/fold) hurt LB compared to L3 (multi-seed on full 8,360). Trust full-data multi-seed for final fits.

3. **Trust LB over single-split val.** Repeated wins/losses on val didn't translate to LB. We started using OOF (5-fold) and full-data multi-seed for honest val signal.

4. **val→LB gap is ~0.009-0.015** (sentinel single-split → public LB). Apply this buffer when projecting.

5. **All v2-feature GBM models are 0.997-0.999 correlated.** Different libraries (LGBM, CatBoost, XGBoost) and even different objectives (Tweedie vs L2-on-log) produce nearly identical predictions. Stacking ties simple averaging because there's no decorrelation to exploit.

6. **v3 features (54 added: monthly shape, day-of-week, day-of-month, streaks, time-since-large, type-mix dynamics, 10 hand-crafted 3-way interactions) HURT every model:**
   - CatBoost v3 vs v2: +0.002 worse
   - XGBoost v3 vs v2: +0.003 worse
   - LGBM v3: killed at 2+ hours (pathological — likely 3-way interactions × 517 features × deep trees)
   - **DO NOT USE v3 features**. Stick with v2 (`real_features_v2.parquet`, `synthetic_features_v2.parquet`).
   - Hypothesis why: many shape stats (skew, kurt) unstable for low-activity customers; 3-way interactions explode value range; tree-based models naturally find interactions through nested splits, so the hand-crafted ones add noise.

7. **Linear (Lasso) hits a ceiling at val ~0.55.** Hand-crafted interactions weren't enough. Tree-based models capture non-linearity natively.

---

## NEXT MOVE — multi-window target augmentation

This is the structural change to break past 0.379 cutoff. Sam green-lit it.

**Idea:** train on multiple historical 3-month prediction windows simultaneously, not just Nov-Jan.

| Window | Cutoff | Target window | Customers | Source |
|--------|--------|---------------|-----------|--------|
| Real | 2015-10-31 | Nov 2015 – Jan 2016 | 8,360 | Train.csv labels |
| Synth-1 | 2015-07-31 | Aug 2015 – Oct 2015 | 11,944 | computed from txn |
| Synth-2 | 2015-04-30 | May 2015 – Jul 2015 | 11,944 | computed from txn |
| Synth-3 | 2015-01-31 | Feb 2015 – Apr 2015 | 11,944 | computed from txn |

Stacked: ~44,000 training rows (5× current). Same feature definitions, different cutoffs. Tree model learns "given features ending at any cutoff, predict next 3 months" — a more general function.

**Implementation steps:**

1. **Build features at 3 historical cutoffs** (we only have synthetic 2015-07-31 and real 2015-10-31). Need to add cutoffs for 2015-04-30 and 2015-01-31. Reuse `scripts/03_features.py:build_full_matrix()` — call with new cutoffs.
2. **Build synthetic targets** for those cutoffs (3-month txn count starting at cutoff+1 day, ending +3 months). Use `scripts/utils.py:build_synthetic_holdout()` adapted with new date ranges.
3. **Stack training data**: ~44k customer-window rows.
4. **Train LGBM/CatBoost/XGBoost** with `slow_lr_smaller` config + multi-seed (5-7 seeds).
5. **Predict on real_features (2015-10-31 cutoff)** for the 3,584 test customers.
6. **Ensemble + submit.**

**Use v2 features only**, not v3.

**Risks to guard against:**
- Drift: 2014-Q4 customers may differ from 2015-Q4. Mitigate by sticking to recent windows only (don't go before Jan 2015).
- Short histories at earlier cutoffs: customers without much pre-2015 history will have many zero features at the Jan 2015 cutoff. Add a `history_length_months` feature so the model can condition on it.
- Holiday seasonality leakage: Nov-Jan target window has holiday surge; Aug-Oct doesn't. Model needs to learn this from features (we have lag_12m features, holiday-window history).

**Expected lift:** 5x training data should reduce variance materially. Best case: ~0.005-0.010 LB improvement → 0.373-0.378 LB → top 25.

## ALSO RUN IN PARALLEL — per-customer AR(p) for ensemble diversity

Sam asked. Quick AR(p) fit per customer on monthly count history. Predict Nov/Dec/Jan, sum.

```python
# Per customer:
# monthly_t = a + b1*month_{t-1} + ... + b3*month_{t-3} + b4*month_{t-12}
# OLS on history, forecast 3 months
```

Sub-millisecond per fit, ~1 min for all 11,944. May add diversity if predictions are decorrelated from GBMs (no guarantee — most signal already in our lag features).

If it works, add to ensemble with low weight (0.05-0.10). If not, ignore.

---

## Final 2 submission selection strategy (private LB)

Zindi requires picking 2 submissions before deadline; private LB scored on those.

Current candidates (ranked by expected reliability):
1. **E4_avg_l7_l8_l10** (current best LB 0.3833) — known good, multi-model ensemble
2. **L7_lgbm_v2** (LB 0.3875) — single model, lower ensemble-overfitting risk
3. (after multi-window augmentation lands) the new ensemble

**Recommended pick once we have multi-window result:**
- Slot 1: best LB submission so far (likely the new multi-window ensemble)
- Slot 2: E4 (known good, hedges if new ensemble doesn't generalize to private split)

Diversifying across feature/training paradigms is sensible — don't pick two near-identical submissions.

---

## Sam's known blind spots — guard rails

- `df.drop()` without reassignment → silent no-op. Always `df = df.drop(...)`.
- `metric(y_pred, y_true)` reversed → should be `(y_true, y_pred)`. Positional check.
- Mean imputation as default → consider sentinel/median/"unknown" bucket.
- Test imputation using test's own mean → must use train's stats.

---

## Daily submission quota

Zindi: 10/day, 300 total. Cumulative used so far: ~12-15 (across multiple days). Plenty of total budget; daily quota matters before deadline. Today probably 7-9 used (B1, B2, L2, L4, L5, L7, E1, E4, E7) → 1-3 left today.

---

## GSD workflow

This project uses Get Shit Done planning. Phases in `.planning/ROADMAP.md`. State in `.planning/STATE.md`. Commands: `/gsd-progress`, `/gsd-plan-phase N`, `/gsd-execute-phase N`.

Streamlined: skipping codebase mapping, skipping per-phase research, skipping verifier. Plan-checker enabled.

---

*Last updated: 2026-04-29 after extensive Phase 4 modeling. Multi-window augmentation pending.*
