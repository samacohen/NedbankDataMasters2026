# Nedbank Transaction Volume Forecasting Challenge — Project Guide

This is a Zindi competition. Predict `next_3m_txn_count` (Nov 2015 – Jan 2016) for 3,584 held-out customers using ~34 months of transaction history + financials + demographics. Metric: **RMSLE**. Comp closes **2026-05-03**. Top 25 → finale invite (9 May, JHB). Top 50 → 48-hr code review.

**Sam's current public LB best: 0.37832 (E27 — balanced 7-model w/ MLP).** Top 25 cutoff is **0.379**. **CLEARED by 0.00068.** Push for buffer + private-LB safety still recommended.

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
│   ├── 05_ensemble_v4.py           # E9-E16 (4-model + L14, arith and geometric blends)
│   ├── 06_stacking.py              # Ridge meta on 5-fold OOF — ties simple averaging
│   ├── 07_multiwindow_build.py     # 4-cutoff stack (~42k rows) → multiwindow_train_v2.parquet
│   ├── 08_lgbm_multiwindow.py      # L14: LGBM on stacked 42k rows (LB 0.3880)
│   ├── 08b_lgbm_mw_weighted.py     # L15: weighted MW LGBM — 0.999 corr w/ L14, redundant
│   ├── 09_catboost_multiwindow.py  # L16: CatBoost MW (Pearson 0.966 vs L8 — most decorrelated)
│   ├── 10_xgboost_multiwindow.py   # L17: XGBoost MW (Pearson 0.961 vs L10)
│   ├── 11_mlp_multiwindow.py       # L18: MLP on MW (256-128, 5-seed, QuantileTransformer)
│   ├── 12_arp_per_customer.py      # L19: per-customer AR(p) on monthly history
│   ├── 13_lgbm_diverse.py          # L20A/B/C: hp-diverse LGBM — DEAD END
│   ├── 14_extratrees.py            # L21: ExtraTrees on MW — DEAD END
│   ├── 15_quantile_lgbm.py         # L22: Quantile LGBM (q=0.5) — DEAD END
│   ├── 16_mlp_wider.py             # L23: 512-256-128 MLP — DEAD END
│   ├── 17_oof_stacking.py          # E60 (lean OOF stacking) — LOST
│   ├── 18_proper_oof.py            # PROPER 5-fold customer-grouped OOF for all 7 base models
│   ├── 19_isotonic_calibration.py  # E70-73: log-space isotonic on OOF — overfits
│   ├── 20_weight_optimization.py   # E80/E81: Nelder-Mead weights — overfits
│   ├── 21_combined_cal_and_weights.py # E90-93: cal+weights — LOST (most overfit)
│   ├── 22_holiday_features_lgbm.py # L26: holiday features — 0.1% importance, dead end
│   ├── 23_feature_subset_lgbm.py   # L27: demo+fin only — most decorrelated but doesn't transfer
│   └── 24_ensemble_with_l27.py     # E100-103, E105-107: L27 blends — all LOST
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
| **E4** | avg(L7, L8, L10) | 0.3833 | previous best (3-model trio) |
| E7 | weighted (0.4·L7 + 0.25·L8 + 0.25·L10 + 0.1·L9) | 0.3839 | |
| E8 | Ridge meta-stacked | not submitted | OOF 0.376, ties simple avg — would be ~0.385 |
| L11/L12/L13 | v3 versions | not submitted | v3 features hurt — see below |
| L14 | LGBM multi-window (4 cutoffs stacked, 42k rows) | 0.3880 | weak standalone but DECORRELATED (Pearson 0.983 vs L7) |
| L15 | weighted MW LGBM (2015_10 weight=4) | not submitted | 0.9991 corr w/ L14, redundant |
| L16 | CatBoost multi-window | not submitted alone | sentinel 0.386, Pearson 0.966 vs L8 (more decorrelated than L14 vs L7) |
| L17 | XGBoost multi-window | not submitted alone | sentinel 0.387, Pearson 0.961 vs L10 (most decorrelated MW pair) |
| E11 | 0.30·L7 + 0.25·L8 + 0.25·L10 + 0.20·L14 | 0.3812 | first MW-blended ensemble, beat E4 by 0.0021 |
| E22 | equal 6-way: L7+L8+L10+L14+L16+L17 / 6 (= 0.5·v2_trio + 0.5·MW_trio) | 0.3797 | previous best — first 6-model MW-blended ensemble |
| E25 | geometric 6-way (same models, log-space mean) | 0.3816 | LOST — geometric pulled predictions slightly low. Lesson: arithmetic averaging is right for this calibration. |
| L19 | AR(p) per customer (lags 1,2,3,12 OLS, recursive 3m forecast) | not submitted alone | train RMSLE 0.636, Pearson **0.89** vs v2 (most decorrelated model in pool) but standalone too weak |
| E30 | 0.475·v2_trio + 0.475·mw_quad + 0.05·ARP | 0.3829 | LOST — even 5% ARP weight added more bias than the decorrelation could overcome. AR(p) is dead. Don't try higher ARP weights. |
| L20A/B/C | hp-diverse LGBM (deep+fast / shallow+slow / DART) on MW stack | not submitted | DEAD END — all three are 0.997-0.999 correlated with E27, no decorrelation despite very different hyperparams. Lesson: data dominates within LGBM family on this dataset. DART (L20C) also broken (sentinel 0.419, pred mean 115 vs target 145). |
| L21 | ExtraTrees on MW stack (random splits, 500 trees × 3 seeds) | not submitted alone | bagged val 0.353, Pearson 0.993 vs E27 (similar to MLP) BUT 0.992-0.994 vs v2 trio — structurally a "v2-like" model on random splits, not a real MW dimension |
| E38 | 0.5·v2_trio + 0.5·(L14+L16+L17+MLP+L21)/5 — L21 in MW cluster | 0.37934 | LOST |
| E40 | 0.5·(L7+L8+L10+L21)/4 + 0.5·MW_quad — L21 in v2 cluster | 0.37950 | LOST. ExtraTrees doesn't decorrelate enough. |
| E51 | trimmed mean of base 7 (drop top + bottom per customer) | 0.37938 | LOST — aggregation function changes don't help here. |
| L22 | Quantile LGBM (q=0.5) on MW stack | not submitted | bagged val 0.372, 0.99 corr w/ E27, redundant |
| L23 | Wider MLP (512-256-128) on MW stack | not submitted | bagged val 0.359, **0.997 corr w/ L18** — basically the same model, redundant. |
| L25 | OOF-stacking meta (LGBM trained on L14/L16/L17/L18 OOF preds) | via E60 | meta CV val 0.382 (vs simple-mean 0.387, +0.0047 improvement); meta importance L17:38%, L16:34%, L14:28%, **L18:0.5%** — meta ignores MLP because OOF MLP was capped to 80 iters for speed. Test max 960 (heavily suppressed vs E27's 1723). |
| E60 | 0.5·v2_trio + 0.5·meta(L14,L16,L17,L18) | 0.38062 | LOST — meta over-suppressed legitimate high-activity predictions. |
| L25 | proper 5-fold customer-level OOF for all 7 base models | (infrastructure) | OOF→LB gap is ~0.005 for E27 (OOF 0.37308 vs LB 0.37832). Useful for tuning but optimistic. |
| E90 | per-model log-isotonic calibration + Nelder-Mead optimal weights | 0.38075 | LOST. |
| E92 | per-model log-isotonic calibration + E27 weights (cal-only test) | 0.37923 | LOST. **Verdict: calibration ITSELF overfits to OOF on this dataset. Drop the whole calibration line.** OOF→LB gap was +0.005 for E27, +0.012 for E92, +0.015 for E90 — overfit penalty scales with OOF "improvement". 8,355-customer OOF contains train-specific patterns that don't transfer to test. |
| L18 | MLP on multi-window stack (256-128 hidden, QuantileTransformer, 5-seed) | not submitted alone | bagged in-bag val 0.346, Pearson 0.974-0.979 vs v2 trio (decorrelated), 0.99 vs MW trio (same training data) |
| L26 | LGBM-MW + holiday/seasonal features (Dec/Nov/Jan flags + customer holiday history) | not submitted | sentinel 0.38554 (+0.001 vs L14), 0.9993 corr w/ L14. Holiday features got 0.1% importance — model already knew holiday seasonality from existing m11/m12 features. Dead end. |
| L27 | LGBM-MW on DEMO+FIN ONLY (no transaction features) | not submitted alone | Sentinel 0.645, pred mean 120 vs target 145, but **Pearson 0.834 vs E27 — most decorrelated model ever found**. 3× more decorrelated than AR(p). |
| L28 | LGBM-MW on TXN ONLY (no demographics) | not submitted | sentinel 0.389, 0.9980 corr w/ E27. Redundant. |
| E101 | 0.90·E27 + 0.10·L27 (10% raw L27) | 0.38140 | LOST — bias from L27's 120 mean dragged ensemble down. |
| E106 | 0.90·E27 + 0.10·(L27 × 1.158, mean-calibrated to E27) | 0.38401 | LOST badly — even with bias removed, L27's decorrelation was a train-set artifact that didn't transfer to test. **L27 path is dead.** |
| **E27** | **0.5·v2_trio + 0.5·avg(L14,L16,L17,MLP)** — balanced clusters w/ MLP added | **0.37832** | **CURRENT BEST — clears top-25 cutoff. MLP's 0.974 decorrelation from v2 was enough.** |

**Sam needs to register at `register.data.challenge.nedbank.co.za` before deadline (separate from Zindi).** Confirm done.

---

## Key strategic findings (battle-tested learnings)

1. **More features > fewer.** Top-K pruning to 300 hurt LB even though val improved. The single-split val signal is misleading; it overfits to the 80/20 split through repeated tuning.

2. **More training data > better val.** L5 (5-fold CV with 6,688/fold) hurt LB compared to L3 (multi-seed on full 8,360). Trust full-data multi-seed for final fits.

3. **Trust LB over single-split val.** Repeated wins/losses on val didn't translate to LB. We started using OOF (5-fold) and full-data multi-seed for honest val signal.

4. **val→LB gap is ~0.009-0.015** (sentinel single-split → public LB). Apply this buffer when projecting.

5. **All v2-feature GBM models are 0.997-0.999 correlated.** Different libraries (LGBM, CatBoost, XGBoost) and even different objectives (Tweedie vs L2-on-log) produce nearly identical predictions. Stacking ties simple averaging because there's no decorrelation to exploit. **BUT — multi-window training breaks the correlation:** L14 (LGBM on 4-cutoff stack) sits at 0.983-0.988 Pearson vs the v2 trio. That's enough decorrelation for a 0.0021 LB gain in ensemble even though L14 is slightly worse standalone (0.388 vs L7's 0.3875).

8. **Hyperparameter-diverse LGBM ALSO doesn't decorrelate.** Tested 3 configs (deep+fast, shallow+slow, DART) on MW stack — all sit at 0.997+ correlation with E27 and 0.99+ with L14. The data dominates within the LGBM family. For genuine decorrelation you need a different MODEL CLASS (MLP gave 0.974) or different DATA (multi-window gave 0.96-0.99) — not different hyperparameters.

6. **v3 features (54 added: monthly shape, day-of-week, day-of-month, streaks, time-since-large, type-mix dynamics, 10 hand-crafted 3-way interactions) HURT every model:**
   - CatBoost v3 vs v2: +0.002 worse
   - XGBoost v3 vs v2: +0.003 worse
   - LGBM v3: killed at 2+ hours (pathological — likely 3-way interactions × 517 features × deep trees)
   - **DO NOT USE v3 features**. Stick with v2 (`real_features_v2.parquet`, `synthetic_features_v2.parquet`).
   - Hypothesis why: many shape stats (skew, kurt) unstable for low-activity customers; 3-way interactions explode value range; tree-based models naturally find interactions through nested splits, so the hand-crafted ones add noise.

7. **Linear (Lasso) hits a ceiling at val ~0.55.** Hand-crafted interactions weren't enough. Tree-based models capture non-linearity natively.

---

## Multi-window target augmentation — DONE (partial win via ensemble path)

Tested. Standalone L14 (LGBM on stacked 4-cutoff data, 42k rows) was slightly worse than L7 (0.388 vs 0.3875). BUT the predictions are decorrelated from the v2 trio at Pearson 0.983-0.988 (vs 0.997+ within the trio). Adding L14 at 20% weight to the v2 trio dropped LB from 0.3833 → 0.3812 (E11). **The ensemble was the win, not the standalone model.**

What we built:
- `scripts/07_multiwindow_build.py` — stacks 4 cutoffs (2015-01, 04, 07, 10), 42,659 train rows, adds `cutoff_month` feature, filters zero-history rows. Outputs `multiwindow_train_v2.parquet`, `multiwindow_test_v2.parquet`.
- `scripts/08_lgbm_multiwindow.py` — L14, sentinel-trains on early 3 cutoffs (val on 2015_10 with real labels = LB-like signal), final 7-seed bag on full 4-window stack. Sentinel val 0.385.
- `scripts/08b_lgbm_mw_weighted.py` — L15, same but with weight=4 on 2015_10 rows. Sentinel basically identical (0.385). Output 0.9991 corr with L14 → redundant, not submitted.
- `scripts/05_ensemble_v4.py` — built E9-E16 (4-model arith and geometric blends with L14 at varying weights).

**Why weighting didn't help L15:** the LGBM regressor's predictions are well-calibrated regardless of sample weight (log-RMSE optimum is geometric mean conditional on features, weights affect variance not the conditional mean). Sample weighting is the wrong knob for fixing target-distribution shift here.

## CONCLUSIVE DEAD ENDS — DO NOT RETRY

Each of these was tested with proper sentinel + LB submission and lost. Listed with hypothesis killed:

1. **Geometric-mean ensemble (E25):** 0.3816 vs 0.3797. Geometric biases predictions slightly low; arithmetic averaging is metric-aligned for our prediction calibration.
2. **AR(p) per-customer time-series (E30):** 0.3829 vs 0.3812. Decorrelation 0.926 wasn't enough to overcome standalone weakness (RMSLE 0.636).
3. **Hyperparameter-diverse LGBM (L20A/B/C):** all 0.997+ correlated with E27. Data dominates within LGBM family; different hyperparams produce nearly identical predictions.
4. **ExtraTrees (L21, E38, E40):** Pearson 0.993 with E27. Modestly decorrelated from L16/L17 (0.967) but not enough — both v2 and MW cluster placements lost.
5. **Quantile LGBM L22 / Wider MLP L23:** L22 is 0.99 corr with E27 (redundant); L23 is 0.997 corr with L18 (essentially the same model).
6. **Trimmed mean / median aggregation (E51):** 0.37938. Aggregation function changes don't move the needle when models are this correlated.
7. **OOF-driven stacking with LGBM meta (E60):** 0.38062. Meta over-suppressed extreme high predictions; OOF MLP weakness biased the meta.
8. **Isotonic calibration of E27 (E92, E70-E73):** All lost. Per-model calibration overfits to OOF; OOF→LB gap widened by 0.007 from raw to calibrated.
9. **Nelder-Mead weight optimization (E80, E90, E91):** All lost. 6 free parameters fit to 8,355 OOF customers overfits to OOF noise. Found optimal-on-OOF weights don't transfer to test.
10. **Holiday/seasonal features (L26):** Got 0.1% importance — model already knew holiday seasonality through existing per-month features.
11. **Feature-subset LGBM demo+fin only (L27, E101, E106):** Standalone too weak (RMSLE 0.645) AND its 0.834 correlation didn't transfer to test. Even mean-calibrated, lost by 0.006 on LB.

**The unifying lesson:** every optimization driven by OOF or in-sample signals overfits. Every weak-but-decorrelated model fails the bias-vs-variance tradeoff on the actual test set. The 8,355-customer training population behaves measurably differently from the 3,584 test customers — improvements that look real on OOF have a 50-200% overfit penalty when projected to LB.

## ⚠️ THE OOF→LB OVERFIT TAX (most important learning)

This was discovered the hard way today. Documenting precisely:

| Submission | OOF RMSLE | LB | OOF→LB gap |
|---|---|---|---|
| E27 baseline | 0.37308 | 0.37832 | +0.005 |
| E92 (cal only) | 0.36738 | 0.37923 | +0.012 |
| E90 (cal+optimal weights) | 0.36561 | 0.38075 | +0.015 |

**The gap GROWS as OOF improves.** This means:
- Any "improvement" of magnitude X on OOF translates to ~X/2 to negative on LB
- The OOF set leaks customer-level information that doesn't apply to test customers
- Even with proper GroupKFold by UniqueID, the train-vs-test population has structural differences
- **Don't trust OOF for tuning beyond rank-ordering.** A 0.001 OOF improvement is statistical noise; a 0.005 OOF improvement is mostly overfit; a 0.01 OOF improvement is almost certainly overfit.

**The only trusted signal is LB itself.** Each LB submission is a precious data point. Don't burn them on OOF-driven tuning — burn them on submissions of genuinely new model content.

## What HAS worked (stick with these patterns)

1. **Multi-window training** — different DATA (4 cutoffs stacked) → 0.96-0.99 correlation breakthrough vs same-data variants.
2. **Different model class** — MLP gave 0.974 correlation vs v2 trio. The single architecture change that worked.
3. **Equal-weight cluster averaging** — E27's 0.5/0.5 v2/MW structure has no overfitting risk because it has zero free parameters.
4. **Multi-seed bagging on full train** — variance reduction without overfitting.

## Open angles for tomorrow's brainstorm (NEW DIRECTIONS ONLY)

These are angles we have NOT tested. None are guaranteed to work; some may be wild. Prioritize by *novelty over current dead-end space*.

### Idea 1 — Per-month target decomposition
Train 3 separate models: one for "month +1 after cutoff", "month +2", "month +3". Sum predictions for final 3-month total. Each sub-model can specialize. Risk: Jan 2016 is outside our txn data, so we can only validate on synthetic-window per-month targets.

### Idea 2 — Customer-segmentation modeling
Cluster customers (KMeans on demographics or txn-pattern shape), train a separate ensemble per cluster. Captures heterogeneous patterns the single-model approach can't. Risk: each segment has fewer training rows, hard to get OOF.

### Idea 3 — Predict from transformed targets
Instead of `next_3m_txn_count`, train models on:
- `log(next_3m_txn_count / lag_3m_txn_count)` (relative change ratio)
- `next_3m_txn_count - lag_3m_txn_count` (absolute delta)
Then add lag back to recover counts. Different bias structure may be decorrelated.

### Idea 4 — TARGET as a derivative of the customer's recent count distribution
The model currently predicts the count directly. Alternative: predict the *quantile rank* the customer's 3-month-future count will be in (e.g., 0.5 = median customer in test pool). Then convert quantile back to count via train-target distribution. Robust to distribution shift.

### Idea 5 — Pseudo-labeling with E27
Use E27's test predictions as pseudo-labels to retrain a model on (train + test) features. The retrained model has seen the test feature distribution and may be calibrated to it. Risk: standard pseudo-labeling pitfall — confirms own predictions.

### Idea 6 — Two-stage prediction (zero-inflation handling)
First model: classifier — "will this customer have any transactions in next 3 months?" (binary).
Second model: regressor — "given they have transactions, how many?" (count regression on non-zero subset).
Multiply. Useful if zero-target rate is non-trivial (it's ~0.5% on training, but private test split unknown).

### Idea 7 — Customer trend extrapolation as a feature, not a model
Instead of training AR(p) as a separate model (failed), use AR(p) prediction as an EXTRA FEATURE for the existing GBM models. The GBM can decide whether to trust it. This is feature engineering, not model ensembling.

### Idea 8 — Per-customer model selection
For each customer, examine which of L7/L14/L16/L17/MLP would most accurately predict THEIR target (in OOF). Train a meta-classifier predicting which base model to trust per-customer. Then use that selection for test. Different from stacking — stacking always blends; selection picks one.

### Idea 9 — Augment training with PERMUTED-customer rows
Take pairs of customers, swap parts of their feature vectors, blend their targets proportionally. Synthetic training data. Mixup for tabular. Risk: tabular mixup is finicky.

### Idea 10 — Use the v3 features SPARINGLY (not all 54)
v3 hurt every model when we added all 54. But maybe 3-5 of the 54 were actually useful. Greedy forward feature selection on v3 features over E27's structure could find the helpful subset.

## Final 2 submission selection strategy (private LB)

Zindi requires picking 2 submissions before deadline; private LB scored on those.

Candidates ranked by public LB:
1. **E27_balanced_w_mlp** (LB 0.37832) — best so far, 7-model with MLP. Multi-window + MLP exposure.
2. **E22_v2_mw_balanced** (LB 0.3797) — 6-model, MW exposure but no MLP.
3. **E11_mod_l14** (LB 0.3812) — 4-model, less MW exposure.
4. **E4_avg_l7_l8_l10** (LB 0.3833) — fully v2, no MW/MLP exposure.

**Recommended pick (current state):**
- Slot 1: **E27** — best public LB, in top-25.
- Slot 2: **E4** — safest hedge, completely different paradigm (no MW, no MLP).

Why E4 over E22 for slot 2:
- E27 + E22 are too similar (both MW-heavy). If MW *systematically* fails on private LB, BOTH submissions fail.
- E27 + E4 hedges across the biggest paradigm difference. If MW is fine privately, E27 wins. If MW fails, E4 saves you with its 0.3833 (still well above competition median).
- E4's 0.005 LB gap vs E27 is small enough that worst-case private rank stays competitive.

---

## Sam's known blind spots — guard rails

- `df.drop()` without reassignment → silent no-op. Always `df = df.drop(...)`.
- `metric(y_pred, y_true)` reversed → should be `(y_true, y_pred)`. Positional check.
- Mean imputation as default → consider sentinel/median/"unknown" bucket.
- Test imputation using test's own mean → must use train's stats.

---

## Daily submission quota tracking

Zindi: 10/day, 300 total.

**Day 1 (2026-04-30 — yesterday):** 8 of 8 used. E22 win, E25 loss, E30 loss, **E27 win [best 0.37832]**, E38 loss, E40 loss, E51 loss, E60 loss. Pattern: every variant beyond E27 lost.

**Day 2 (today, post-context-clear):** 5 of 10 used. ALL LOSSES.
- E60 (lean OOF stack via 17_oof_stacking.py): 0.38062 — meta over-suppressed extremes
- E90 (cal+optimal weights): 0.38075 — full overfit cascade
- E92 (cal only): 0.37923 — calibration alone overfits
- E101 (raw L27, 10%): 0.38140 — L27 bias dragged ensemble down
- E106 (mean-cal'd L27, 10%): 0.38401 — even bias-corrected, L27's decorrelation didn't transfer

**Cumulative since project start: ~27-30 submissions. E27 is still best.**

---

## GSD workflow

This project uses Get Shit Done planning. Phases in `.planning/ROADMAP.md`. State in `.planning/STATE.md`. Commands: `/gsd-progress`, `/gsd-plan-phase N`, `/gsd-execute-phase N`.

Streamlined: skipping codebase mapping, skipping per-phase research, skipping verifier. Plan-checker enabled.

---

## Where this leaves us — summary for fresh-context brainstorm

**Status:** E27 = 0.37832 LB. Top-25 cutoff 0.379. Buffer = 0.00068. In top-25 zone but thin.

**What we've conclusively ruled out:** see the 11-item DEAD ENDS list above. The big learning: every OOF-driven optimization technique overfit. Every weak-but-decorrelated model failed bias-vs-variance on test. Every aggregation-function or weight tweak around E27 lost on LB.

**The OOF→LB overfit tax** is the single most important learning. Any future technique that uses OOF for tuning needs to factor in a 50-200% overfit penalty.

**What might still work** (untested ideas in "Open angles for tomorrow's brainstorm" above): per-month decomposition, customer segmentation, target transformations, pseudo-labeling, two-stage zero-inflation, AR(p)-as-feature, per-customer model selection, mixup augmentation, sparse v3 feature selection.

**Prep for fresh-context brainstorm:** read this CLAUDE.md fully, especially the DEAD ENDS list and OOF OVERFIT TAX section. Then pick 1-2 ideas from "Open angles" with strongest first-principles motivation and brainstorm how to implement them efficiently. Don't re-derive learnings already documented here.

**Final 2 submission picks:** Slot 1 = E27 (best LB). Slot 2 = E4 (safest hedge — fully v2, no MW/MLP exposure). Don't pick two MW-heavy ensembles.

---

*Last updated: 2026-05-01 (Day 2 EOD). Tested 5 submissions today, all losses. Critical findings: OOF→LB transfer is broken (50-200% overfit tax); calibration overfits; weight optimization overfits; weak-decorrelated models (AR(p), L27) don't help on test even when correlation looks great on train. E27 = 0.37832 still best, in top-25. Tomorrow: clean-context brainstorm of NEW directions (per-month decomposition, customer segmentation, target transforms, pseudo-labels).*

---

# 🎯 FINALE PREP CHEAT SHEET — Saturday 9 May 2026

**STATUS UPDATE (2026-05-04):** Sam came **12th on private LB** with E111. Got finals invite. RSVP'd. Code review submission complete (notebook + docs + zip). Now prepping for in-person finale at Nedbank Sandton.

**Format on the day:** Mini TED Talks, **1:1 sessions with Nedbank data leaders & hiring managers**, **team challenge ("The Rescue Project")**, prize-giving. The 1:1s and team challenge are where Sam will be asked to explain his solution.

**Sam wants to be quizzed on the pipeline before the finale.** When Sam says "let's quiz" or similar, Claude should drill him on the items below: ask interview-style questions, grade answers harshly, fill gaps.

---

## E111 in one paragraph (Sam should be able to recite this)

E111 is a balanced 0.5/0.5 average of two clusters: a **v2 trio** (LightGBM + CatBoost + XGBoost trained on a 463-feature single-cutoff matrix at 2015-10-31) and a **multi-window quad** (LightGBM + CatBoost + XGBoost trained on a 4-cutoff stacked dataset, plus an MLP for paradigm diversity). The 6 GBMs each receive an additional `arp_pred` feature: a per-customer 3-month forecast from an OLS autoregression on monthly transaction counts (lags 1, 2, 3, 12). The MLP intentionally does NOT use `arp_pred` (we tested and it hurt LB). All seeds fixed. The ensemble has zero learned weights — anything tuned on out-of-fold predictions overfits on this dataset (the OOF→LB tax is the central learning).

**Final formula:** $E_{111} = 0.5 \cdot \text{mean}(L7arp, L8arp, L10arp) + 0.5 \cdot \text{mean}(L14arp, L16arp, L17arp, L18)$

Public LB: **0.37797**. Private LB: **12th place**.

---

## The 9 sections — memorize-cold facts per section

### Section 1 — The Problem
- **3,584 test customers, 8,360 train, 11,944 total** (disjoint)
- **History ends 2015-10-31. Target window = Nov 2015 – Jan 2026 (we never see those transactions).**
- **Metric: RMSLE = sqrt(mean((log1p(pred) - log1p(actual))²)). Penalizes RELATIVE error. Predictions clipped ≥ 0.**
- Train target: mean 145, median 102, max 1794, **zero customers in train: 0**.

### Section 2 — The Data
- 5 raw files: `Train.csv` (2 cols), `Test.csv` (1 col), `demographics_clean.parquet` (17 cols), `financials_features.parquet` (6 cols, 372k rows), `transactions_features.parquet` (9 cols, **18M rows**).
- Transactions: `IsDebitCredit` ∈ {Debit, Credit}. **13 transaction types**, **8 batch types**.
- Parquet for big files (5-10× faster than CSV, preserves dtypes).
- On load: `assert disjoint(train_ids, test_ids)`, `assert all_ids ⊂ demo`, `assert all_ids ⊂ txn`.

### Section 3 — Feature engineering v1 (≈397 features)
Nine groups:
1. **TXN-AGG** (~50): counts, sums, means, std, max over windows {1m, 2m, 3m, 6m, 12m, all}
2. **TXN-DC** (~30): debit/credit splits per window + ratios
3. **TXN-MONTHLY** (24): per-month counts and amounts last 12 calendar months (m01 = most recent, m12 = oldest)
4. **TXN-DYN** (~10): trend slopes (3m/6m/12m), CV of monthly counts, active months, days since first/last txn, tenure
5. **TXN-BAL** (6): mean/std/max/min/last/range of StatementBalance
6. **TXN-TYPE** (~50): per-type counts (13 types × all/3m/6m) + amounts + Shannon entropy
7. **DEMO** (~200): age (capped [16,100] + flag), log-income + missing flag, one-hot 14 categoricals (rare cities → "OTHER")
8. **FIN** (~25): per-product (Transactional/Investments/Mortgages) NII/NIR mean/sum/std + has_product flags + last NII/NIR + distinct accounts
9. **INT** (13): hand-crafted interactions, each with documented hypothesis

Two parallel matrices at TWO cutoffs: **synthetic_features.parquet (cutoff 2015-07-31)** and **real_features.parquet (cutoff 2015-10-31)**. SAME definitions, only date cutoff differs.

Cleanup: ±inf → NaN → 0.0; all float64; drop AccountID and BirthDate; assert no string cols leak.

### Section 4 — Feature engineering v2 (+66 = 463 total)
Six new groups added to fix v1's gaps:
1. **BATCH-*** (~32): per-batch-type counts/amounts × all/3m/6m (8 batch types — orthogonal to TXN-TYPE)
2. **WEEKLY** (~18): per-week counts/amounts/means for last 1/2/4/8/12/26 weeks (sub-monthly recency)
3. **REVERSAL** (~5): per-reversal-type counts (all + 3m)
4. **ACTIVITY** (4): active days per 1m/3m/6m/12m
5. **RECENCY-RATIO** (2): `txn_count_1m / monthly_typical`, `(txn_count_3m/3) / monthly_typical`
6. **CONCENTRATION** (4): dominant_type_proportion, second_type_proportion, last_week_concentration, last_4w_vs_3m

**v3 was tested and HURT every model** — kurtosis/skew unstable for low-activity customers, 3-way interactions explode value range. v2 is the sweet spot. **DO NOT extend further.**

### Section 5 — Multi-window stack (42,659 rows × 466 features)
- **4 cutoffs: Jan/Apr/Jul/Oct 2015** stacked vertically into ONE DataFrame
- For 3 historical cutoffs (Jan/Apr/Jul): targets COMPUTED from raw txn (filter `start ≤ TransactionDate ≤ end`, groupby UniqueID, count)
- For 2015-10 cutoff: targets from `Train.csv` (only 8,360 train customers — test customers don't have Nov-Jan labels)
- Add `cutoff_month`, `cutoff_year` features so model can learn target-window seasonality
- Filter `customer_tenure_months == 0` (no signal, would mislead)
- Per-cutoff row counts: 11,221 / 11,416 / 11,667 / 8,355 = **42,659**
- Customer appearance: 7,853 customers in 4 cutoffs, 3,509 in 3, 223 in 2, 274 in 1, 85 never (filtered for zero history at all cutoffs)
- Sentinel for MW models: hold out 2015_10 rows (LB-like signal — same cutoff as test, real labels)
- **Why it works:** different DATA → ~0.96-0.99 Pearson with single-cutoff models (vs 0.997+ within single-cutoff family). Decorrelation drives ensemble win.

### Section 6 — AR(p) per-customer feature (the late-game win)
- Per (customer, cutoff): fit OLS `m_t = a + b1·m_{t-1} + b2·m_{t-2} + b3·m_{t-3} + b4·m_{t-12}` on monthly counts
- Recursive 3-step forecast (Nov uses observed lags; Dec uses predicted Nov; Jan uses predicted Nov+Dec). Sum the 3 → `arp_pred`.
- Edge cases: <15 months history → fallback `last_3_months_sum`. Clip to [0, 2×hist_max].
- Computed at 4 cutoffs → `arp_features.parquet` (47,776 rows). Merged into v2 matrices and MW stack.
- **Standalone weak (RMSLE 0.636).** As ensemble member at 5% weight: LOST (E30, bias dominates decorrelation). **As a feature: WON +0.00035 LB.**
- **Asymmetric-bet logic:** trees split axis-aligned, redundant features cost nothing (worst case = ignore). MLP does dot-products across all features — redundant inputs CHANGE the loss landscape and HURT.
- Therefore: **6 GBMs use arp_pred. MLP does NOT** (E112_full7_arp test confirmed this lost 0.00063 on LB).

### Section 7 — The 7 base models
| Model | Library | Data | arp_pred | Seeds |
|---|---|---|---|---|
| L7arp | LightGBM | v2 (8,360 rows) | yes | 7 |
| L8arp | CatBoost | v2 | yes | 5 |
| L10arp | XGBoost | v2 | yes | 5 |
| L14arp | LightGBM | MW (42,659 rows) | yes | 7 |
| L16arp | CatBoost | MW | yes | 5 |
| L17arp | XGBoost | MW | yes | 5 |
| L18 | MLP (sklearn 256→128→1) | MW | **NO** | 5 |

**Three sources of diversity:**
- Library (LGBM leaf-wise / CB oblivious / XGB level-wise) → cross-corr 0.97-0.99
- Data (v2 single-cutoff vs MW 4-cutoff stack, same architecture) → cross-corr 0.96-0.98
- Paradigm (trees vs MLP) → cross-corr 0.97

**Training recipe (every GBM):** Stage 1: sentinel split → find `best_iter` via early stopping (200-250 rounds). Stage 2: refit on FULL training data with `best_iter × 1.05`, multi-seed bag, average test predictions. **NOT 5-fold CV — we tested and it lost ~0.01 LB. More data > better val signal.**

**MLP preprocessing:** `QuantileTransformer(output_distribution="normal", n_quantiles=1000)` because NNs need scaled inputs (trees are scale-invariant).

### Section 8 — The E111 ensemble
$E_{111} = 0.5 \cdot \text{mean}(L7arp, L8arp, L10arp) + 0.5 \cdot \text{mean}(L14arp, L16arp, L17arp, L18)$

Per-model contributions: v2 trio members 16.67% each, mw_quad members 12.50% each. Total = 100%. **Zero free parameters — nothing to overfit.**

**Why TWO clusters not flat 7-way average:** v2 trio is 0.997+ internally correlated (3 redundant copies of same data). Flat 7-way over-weights redundant cluster. Cluster averaging condenses v2 trio into one "v2 vote" worth 50%, balances diversity contribution.

**Why arithmetic mean (tested geometric mean E25 lost, median E50 lost, trimmed mean E51 lost):** simple > clever when models are well-calibrated. Other aggregators introduce bias.

**Why no learned weights (tested Nelder-Mead E80, isotonic calibration E70, Ridge stacking E60 — ALL LOST):** OOF→LB tax. Every 0.001 OOF improvement → +0.0005 to −0.005 on LB. Train-customer OOF doesn't transfer to test-customer LB. Equal weights win because there's nothing to overfit.

### Section 9 — Submission
- **Two formats:** `__raw_local.csv` (raw counts for `evaluate.py`), `__log1p_zindi.csv` (log1p-transformed for Zindi platform).
- **Assertions before write:** row count = 3,584; UniqueIDs match Test.csv exactly; all preds ≥ 0; no NaN; no duplicates.
- Submission ID: `PzrNhzQ4`. Filename: `E111_full_arp__log1p_zindi.csv`. Submitted 30 April 12:41.

---

## Common misconceptions — clarified

| Misconception | Reality |
|---|---|
| "synthetic = train, real = validation" | NO — both are FEATURE matrices for ALL 11,944 customers at different DATE cutoffs. Train/test split is by CUSTOMER within the real matrix. |
| "Group 7 (DEMO) is one aggregated score" | NO — it's ~200 SEPARATE binary/numeric columns. Each customer has a 200-dim profile vector. Trees split on individual columns. |
| "MW is 4 separate datasets" | NO — MW is ONE DataFrame with 42,659 rows. The 4 cutoffs are interleaved as rows, distinguished only by the `cutoff_month`/`cutoff_year` columns. |
| "Each customer has 4 months of data in MW so 11k × 4 = 42k" | Almost — it's 4 CUTOFFS not months. Most train customers (7,853) appear 4× (once per cutoff). Test customers (3,509) appear 3× (no 2015_10 row). Some (497) appear fewer times (filtered for zero pre-cutoff history). |
| "LightGBM is greedy on certain datasets but not others" | NO — leaf-wise greedy growth is a property of the LIBRARY, not the dataset. Same algorithm for L7arp and L14arp. |
| "We tune ensemble weights to optimize" | NO — zero learned weights. Anything tuned on OOF overfits. 0.5/0.5 is fixed structurally. |
| "AR(p) is a model in the ensemble" | NO — it's a FEATURE. Standalone AR(p) lost as ensemble member (E30). As feature: won +0.00035 LB. |

---

## Likely interview questions + crisp answers

### "Walk me through your pipeline."
Five sentences: "I built per-customer feature matrices from transactions, demographics, financials, with hand-crafted interactions — 463 features per customer at the 2015-10-31 cutoff. I then created a multi-window stack by replicating the same features at 3 earlier cutoffs (Jan/Apr/Jul 2015) with their own 3-month-future targets, giving 42k training rows. I added a per-customer AR(p) forecast as one extra feature. I trained 7 base models — LightGBM, CatBoost, XGBoost on the v2 single-cutoff matrix; the same three plus an MLP on the multi-window stack. I ensembled them as 0.5 × mean(v2 trio) + 0.5 × mean(MW + MLP). The final result placed 12th on private LB."

### "Why this metric?"
RMSLE was given. Drives architecture: log1p target transformation, clip predictions ≥ 0, slight over-prediction safer than under (asymmetric log).

### "Why these 3 GBM libraries?"
Different growth strategies (leaf-wise / oblivious / level-wise) → cross-library Pearson 0.97-0.99 (vs 0.997+ within library). Library diversity is a real source of decorrelation; hyperparameter diversity within one library is not (we tested deep+fast / shallow+slow / DART — all 0.997+ correlated).

### "Why an MLP if it's worse standalone?"
Paradigm diversity. Trees split axis-aligned; MLP does continuous transformations. Pearson 0.97 vs the GBMs — meaningfully decorrelated. Standalone is worse but ensemble contribution is positive.

### "Why didn't you use learned ensemble weights?"
We tested Nelder-Mead, isotonic calibration, Ridge stacking — every one lost on LB. The OOF→LB tax: train-customer OOF doesn't transfer to test-customer LB. Equal-weight cluster averaging has zero free parameters → nothing to overfit. This is the central learning of the project.

### "What's your biggest concern about your model?"
Three: (1) cold-start customers (we filter zero-history from train but they exist in test); (2) population shift between train and test (OOF→LB tax suggests structural difference); (3) MLP is the most variable model — bagged val swings 0.36-0.38 across seeds.

### "How would you productionize this?"
Monthly retrain. Cache feature parquets between runs. Pin library versions. Monitor feature-distribution drift (if `txn_count_3m` mean shifts >10% MoM, retrain). Track per-segment performance (low/high income, retail/commercial). Add an explicit cold-start branch for customers with <3 months of history.

### "What did you try that didn't work?"
12 dead ends documented in SOLUTION_DOCUMENTATION.md Appendix A. Headline ones: (1) all OOF-tuned weights lost (Nelder-Mead, isotonic, Ridge stacking); (2) per-month decomposition (Q_LGBM 0.99856 corr with regular MW LGBM — trees decompose internally); (3) MLP with arp_pred lost 0.00063 LB (E112); (4) v3 features (54 added) hurt every model; (5) median/trimmed-mean/geometric ensembles all lost.

### "If you could try ONE more thing, what?"
Honestly — train MLP for more epochs. Bagged MLP val was 0.358 — likely some training-time gain we left on the table. Or: a simple LSTM on raw monthly count sequences as a 4th model class for paradigm diversity.

### "How long to retrain end-to-end?"
~30-40 min fresh from raw data, ~12 min if feature parquets are cached. MLP is the slowest single model (~6 min for 5 seeds).

### "What's the runtime cost in production?"
Inference is fast — 7 base models × 3,584 customers = trivial. The expensive part is feature engineering (~10-15 min for v1 + v2 + multi-window stack). For monthly inference cycle, that's the bottleneck.

### "How would you explain the AR(p) win to a non-technical stakeholder?"
"I added a simple seasonal forecast (using each customer's recent activity history) as one extra input to my main model. The main model uses tree decisions, which can ignore the input if it's not helpful. So the worst case was no change, the best case was a real improvement. It turned out to give a small but real boost."

---

## Quiz mode instructions for next Claude session

When Sam asks to be quizzed:

1. **Don't recap.** He's already learned this. Drill, don't teach.
2. **Ask interview-style questions one at a time.** Wait for his answer before grading.
3. **Be harsh but fair.** Score each answer 0-10. Tell him exactly what's missing or wrong.
4. **Press on weak answers.** "OK but why? What's the tradeoff there? What would happen if I asked X instead?"
5. **Mix question types:**
   - Walk-throughs ("explain how multi-window works")
   - Specific facts ("how many cutoffs in the multi-window stack?")
   - Why questions ("why no learned weights?")
   - Curveballs ("what if I told you you could only submit ONE model — which would you pick?")
   - Stress tests ("explain it like I've never seen ML before" / "explain it to a fellow ML engineer")
6. **Show senior-DS version after correction.** When Sam stumbles, give the model answer he should have used.
7. **Track Sam's recurring blind spots:** confusing v2/synthetic vs train/test, forgetting MLP doesn't have arp_pred, conflating leaf-wise vs level-wise, mistaking MW row count math.

Sample opener: "OK quiz mode. First question: walk me through your pipeline in 60 seconds. Go." (then grade harshly).

