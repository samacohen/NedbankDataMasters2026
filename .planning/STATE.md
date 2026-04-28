# Project State

**Project:** Nedbank Transaction Volume Forecasting Challenge
**Started:** 2026-04-28
**Submission deadline:** 2026-05-03
**Current phase:** Phase 1 — EDA + Data Quality (in progress)

## Phase status

| # | Phase | Status |
|---|-------|--------|
| 1 | EDA + Data Quality | in progress |
| 2 | Baseline + Submission Plumbing | pending |
| 3 | Feature Engineering | pending |
| 4 | Lasso Modeling | pending |
| 4b | LightGBM Pivot (conditional) | conditional |
| 5 | Iteration, Error Analysis, Reproducibility | pending |

## Active work

- Phase 1 — kicking off EDA (load + inspect + leakage scan + seasonality test)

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
