# v1 Requirements

## Data understanding

- [ ] **DATA-01**: All 3 parquet files (transactions, financials, demographics) loaded; shape, dtypes, head/tail printed
- [ ] **DATA-02**: Target distribution (Train.csv) analyzed — histogram, percentiles, skewness, log-transform decision recorded
- [ ] **DATA-03**: Missingness audit per column per file
- [ ] **DATA-04**: Leakage scan — confirm no transaction or financials row dated ≥ 1 Nov 2015
- [ ] **DATA-05**: Join coverage audit — Train/Test customers missing from each feature table flagged
- [ ] **DATA-06**: Holiday seasonality hypothesis tested — does Nov-Jan history (e.g. Nov 2014 – Jan 2015) predict the target better than other 3-month windows?
- [ ] **DATA-07**: Simple lag-feature signal check — correlation of last-3m txn count with target

## Validation

- [ ] **VAL-01**: Temporal holdout constructed — synthetic target = txns Aug-Sep-Oct 2015, features built from history ≤ Jul 2015 only
- [ ] **VAL-02**: Synthetic holdout target distribution compared against actual Train target distribution (sanity check)
- [ ] **VAL-03**: Local RMSLE evaluator wrapper produces both formats — raw counts (for `evaluate.py`) and log1p (for Zindi platform)

## Feature engineering

- [ ] **FEAT-01**: Per-customer transaction-count aggregates over multiple windows (1m, 3m, 6m, 12m, all-time)
- [ ] **FEAT-02**: Per-customer transaction-amount aggregates (mean, median, std, sum) over same windows
- [ ] **FEAT-03**: Transaction-type breakdowns (count and amount per of 13 type categories) — windowed
- [ ] **FEAT-04**: Debit/Credit ratios and signed-amount features
- [ ] **FEAT-05**: Trend slopes — month-over-month txn count change over last 3, 6, 12 months
- [ ] **FEAT-06**: Holiday-window history features (Nov-Jan history of prior years if available)
- [ ] **FEAT-07**: Balance dynamics — mean, std, last-known balance, balance velocity
- [ ] **FEAT-08**: Demographics encoded — one-hot with rare-category bucketing; age computed from BirthDate then BirthDate dropped
- [ ] **FEAT-09**: Financials aggregates — NetInterestIncome and NetInterestRevenue per customer per product
- [ ] **FEAT-10**: Hand-crafted interaction features — income × txn frequency, age × txn frequency, etc., each with documented rationale (no combinatorial blow-up)
- [ ] **FEAT-11**: ALL identifier columns explicitly dropped before model input — UniqueID, AccountID, BirthDate, raw timestamps
- [ ] **FEAT-12**: Feature-to-feature correlation pruning. Training set only. For each pair (a,b) with |corr(a,b)| > threshold (e.g. 0.95), drop whichever has lower |corr(a, target)|. Documents which features were pruned and why.

## Modeling

- [ ] **MOD-01**: Baseline 1 — global mean of target — submitted to Zindi
- [ ] **MOD-02**: Baseline 2 — per-customer carry-forward of last 3-month txn count — submitted to Zindi
- [ ] **MOD-03**: Lasso + greedy forward selection on log1p(target) implemented
- [ ] **MOD-04**: Alpha grid tuned via temporal holdout; stopping criterion (RMSE plateau on val) recorded
- [ ] **MOD-05**: Selected feature set logged; stability check across reasonable alphas
- [ ] **MOD-06**: Refit on full train target; final submission generated
- [ ] **MOD-07**: Pivot decision recorded — if val-RMSLE ≥ 0.10 worse than top public LB → run LightGBM (Phase 4b)

## Submission

- [ ] **SUB-01**: Submission CSV correctly formatted for Zindi (log1p-transformed predictions, non-negative)
- [ ] **SUB-02**: Local-format submission validates against `evaluate.py` (raw counts)
- [ ] **SUB-03**: Best 2 of 300 daily submissions selected for private LB scoring
- [ ] **SUB-04**: Reproducibility notebook runs end-to-end with `seed=42` and produces final submission
- [ ] **SUB-05**: External Nedbank registration completed at `register.data.challenge.nedbank.co.za`

## v2 / out of scope

- Stacked deep ensembles
- Heavy hyperparameter sweeps beyond alpha grid + n-features stopping
- Multi-window CV beyond initial single holdout (added only if needed)
- Transformer-based txn embeddings
- LightGBM as primary (only as Phase 4b pivot)

## Traceability

Filled by roadmap.
