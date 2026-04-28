# Nedbank Transaction Volume Forecasting Challenge

## Context

Zindi competition. Predict `next_3m_txn_count` — the total number of bank transactions each of 3,584 held-out Nedbank customers will make in Nov 2015 – Jan 2016, using up to 34 months of prior transaction history, monthly financial snapshots, and demographics.

- **Project start:** 2026-04-28
- **Submission deadline:** 2026-05-03 (~3 days of focused work)
- **In-person finale:** 9 May 2026 in Johannesburg (top 25 invited)
- **Prizes:** R45–120k Avo vouchers (top 3); top 50 → 48-hr code review; outstanding performers considered for Nedbank data/analytics roles

## Core Value

**Top 3 finish on the Private Leaderboard (70% of test set), with reproducible, code-reviewable submission.** Top 25 (finale invite) is the floor; top 50 (code review eligibility) is non-negotiable.

## Target & Metric

- **Target:** non-negative integer — count of transactions per customer in a fixed 3-month window (Nov 2015 – Jan 2016)
- **Metric:** RMSLE (RMSE on log1p-transformed values)

**Submission format gotcha:** the Zindi platform expects `log1p(predictions)` (it applies RMSE directly to what you submit). The local `evaluate.py` script expects raw counts (it applies `log1p` itself). Submission code must produce both formats and assert non-negative.

## Approach

- **Primary model:** Lasso + greedy forward selection on `log1p(target)`. Stopping criterion = RMSE on validation plateau.
- **Feature engineering** does the heavy lifting on non-linear signal — hand-crafted interaction features (income × txn frequency, age × txn frequency, etc.) so the linear model can pick up effects that would otherwise need a tree model.
- **Validation:** single synthetic temporal holdout. Train fold target = txns Aug–Oct 2015 (reconstructed from txn table), features built from history ≤ Jul 2015. Refit on actual `Train.csv` target (Nov 2015 – Jan 2016) for submission.
- **Pivot trigger:** if best Lasso val-RMSLE is ≥ 0.10 worse than the top public-LB score after Phase 4, branch to Phase 4b (LightGBM on the same feature matrix).
- **Submission cadence:** baseline submission Day 1; then daily submissions to track public LB.

## Key Decisions

| Decision | Rationale |
|----------|-----------|
| Lasso + greedy forward as primary | Sam's MSc methodology — defensible, interpretable, well-suited to top-50 code review |
| Log1p target | RMSLE metric + right-skewed count distribution |
| Single temporal holdout (no k-fold) | Mimics test setup (3-month future window); CV added later if val signal unstable |
| Daily baseline submissions from D1 | Catch leaderboard regressions early; ~5/300 submission cost is cheap |
| Hand-crafted interactions for Lasso | Give linear model non-linear pickup without GBM |
| LightGBM held in reserve | Pivot trigger only — avoids dual-track maintenance |
| Drop ALL identifiers (UniqueID, AccountID, BirthDate) before modeling | Sam's known blind spot; explicit `df = df.drop(columns=[...])` |
| Combine train+test for feature aggregator fitting | Test customer history is freely available; only target is withheld |

## Constraints

- Open-source tools only; no AutoML; no paid services.
- Top 50 reproducibility: final notebook must run end-to-end with fixed seed (`seed=42`).
- Must submit best 2 of up to 300 submissions for private LB.
- Sam must register on `register.data.challenge.nedbank.co.za` before deadline (separate from Zindi entry).

## Out of Scope

- Stacked deep ensembles — won't move LB enough vs. Lasso + GBM at this time budget.
- Heavy hyperparameter sweeps beyond alpha grid + n-features stopping.
- Custom transformer embeddings on `TransactionTypeDescription` — already 13 categorical types, no semantic gain.
- Walk-forward CV across multiple synthetic windows — added only if single holdout is unstable (see Phase 5).
- Reverse-engineering customer identity (explicitly forbidden by competition rules).

## Requirements

### Validated

(None yet — ship to validate)

### Active

See `.planning/REQUIREMENTS.md`.

## Evolution

This document evolves at phase transitions.

After each phase:
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "Core Value" still accurate? → Update if drifted

---
*Last updated: 2026-04-28 after initialization*
