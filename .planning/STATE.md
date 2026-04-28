# Project State

**Project:** Nedbank Transaction Volume Forecasting Challenge
**Started:** 2026-04-28
**Submission deadline:** 2026-05-03
**Current phase:** Phase 4 — Lasso Modeling (in progress)

## Phase status

| # | Phase | Status |
|---|-------|--------|
| 1 | EDA + Data Quality | ✓ complete |
| 2 | Baseline + Submission Plumbing | ✓ complete (B1=1.39, B2=0.503 on public LB) |
| 3 | Feature Engineering + Pruning | ✓ complete (363 features after pruning from 397) |
| 3 | Feature Engineering | pending |
| 4 | Lasso Modeling | pending |
| 4b | LightGBM Pivot (conditional) | conditional |
| 5 | Iteration, Error Analysis, Reproducibility | pending |

## Active work

- Phase 3 — feature engineering

## Phase 2 findings (key takeaways)

| Baseline | Synthetic holdout RMSLE | Actual train RMSLE (proxy for LB) |
|----------|-------------------------|-----------------------------------|
| B1 global mean | 1.4369 | 1.3874 |
| B2 carry-forward (lag-3m) | 0.5723 | **0.4826** |

**Key observations:**
1. **B2 should land around 0.48 on the public LB** — strong starting point with zero modeling.
2. Synthetic holdout systematically OVER-estimates RMSLE by ~0.10 vs actual-target evaluation. The Aug-Oct → Nov-Jan transition seems to involve more behavioural growth than May-Jul → Aug-Oct. **Add ~0.10 RMSLE buffer when comparing val signal to LB position.**
3. pearson(actual_train_target, synthetic_holdout_target) = 0.94 — synthetic proxy is faithful for ranking.
4. Test customer carry-forward predictions: range 0–4340, median 101, mean 142. Some customers have 0 txns in last 3 months → predicted 0.

**Sam's manual step:** upload to Zindi:
- `artifacts/submissions/B1_global_mean__log1p_zindi.csv`
- `artifacts/submissions/B2_carry_forward__log1p_zindi.csv`

## Phase 1 findings (key takeaways)

| Finding | Value | Implication |
|---------|-------|-------------|
| Target distribution | mean 145, median 102, max 1794, skew 2.41 → -0.62 after log1p | **Use log1p target** (nearly symmetric after transform) |
| Min target | 1 (no zeros) | log1p safe; could also use plain log |
| Leakage scan | txn max 2015-10-31, fin max 2015-10-31, 0 leaks | **Clean** |
| Coverage — txn | 11,944/11,944 (100%) | Every customer has txn history |
| Coverage — demo | 11,944/11,944 (100%) | Full demographic coverage |
| Coverage — fin | 11,377/11,944 (95.3%) | 567 customers (403 train + 164 test) need left-join handling |
| Lag-3m txn count vs target | log-pearson **0.9287** | **Single-feature near-ceiling baseline** |
| Lag-12m (same season last year) | log-pearson 0.7725 | Holiday seasonality is NOT dominant — recent persistence is |
| Lag decay | strict — 3m > 6m > 9m > 12m > 15m > 24m | Recency dominates; no seasonal resurgence |
| BirthDate quality | min 1890 → 36 ages > 110, 749 ages < 18, some 0.1-year-olds | Cap at [0,110]; add implausibility flag in Phase 3 |
| AnnualGrossIncome | 6.2% null | Sentinel + missing-flag in Phase 3 |
| txn parquet memory | 3.25 GB in pandas | Polars / chunked aggregation may be needed for FE |

**Key insight:** the strongest single signal is recent persistence (lag-3m), NOT holiday seasonality. This adjusts our feature-engineering priorities.

## Blocked / waiting

- Sam to complete external registration at `register.data.challenge.nedbank.co.za` before deadline (manual step)

## Key risks

- Public LB overfitting (only 30% of test) — daily submission discipline mitigates
- Lasso ceiling — pivot to LightGBM if val RMSLE plateaus uncompetitively
- Submission format gotcha (log1p-vs-raw) — assertion machinery will catch
- Customer ID accidentally retained as feature — explicit drop + post-build assertion

## Decision log

| Date | Decision | Why |
|------|----------|-----|
| 2026-04-28 | Lasso + greedy forward as primary | Sam's MSc methodology, defensible for code review |
| 2026-04-28 | Single temporal holdout, no k-fold initially | Mimics test setup |
| 2026-04-28 | Daily baseline submissions from D1 | Catch regressions early |
| 2026-04-28 | LightGBM as Phase 4b pivot only | Avoid dual-track maintenance |
| 2026-04-28 | Phase 1 EDA: lag-3m → 0.93 log-pearson with target | Adjust Phase 3 priorities: heavy recency (1-6m windows), deprioritise holiday-window history (FEAT-06), add per-month resolution within last 6m |
| 2026-04-28 | BirthDate has implausible values | Cap age [0,110], add `birthdate_implausible` flag |
| 2026-04-28 | B2 carry-forward → 0.48 actual RMSLE | This is the FLOOR our Lasso pipeline must beat |
| 2026-04-28 | Synthetic holdout overestimates RMSLE by ~0.10 vs actual | Apply buffer when interpreting val signal vs LB |
