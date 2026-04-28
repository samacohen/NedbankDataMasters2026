# Roadmap — Nedbank Transaction Volume Forecasting

5 phases over ~3 days of focused work, plus a conditional Phase 4b GBM pivot.

| # | Phase | Goal | Requirements | Estimate |
|---|-------|------|--------------|----------|
| 1 | EDA + Data Quality | Understand data, audit quality, verify leakage scan, test seasonality | DATA-01..07 | ~half day |
| 2 | Baseline + Submission Plumbing | Get on the leaderboard. Submit two trivial baselines. Plumb log1p-vs-raw submission machinery. | VAL-01..03, MOD-01..02, SUB-01..02 | ~2 hrs |
| 3 | Feature Engineering | Rich, interaction-aware feature matrix (~150–300 features) from txns + financials + demographics. ID columns explicitly dropped. | FEAT-01..11 | ~1 day |
| 4 | Lasso Modeling | Greedy forward Lasso on log1p target. Tune alpha, refit, submit. | MOD-03..06 | ~half day |
| 4b | LightGBM Pivot (conditional) | Triggered only if Phase 4 val-RMSLE ≥ 0.10 worse than top public LB | MOD-07 | ~half day |
| 5 | Iteration, Error Analysis, Reproducibility | Squeeze remaining gains, ship reproducibility notebook, select final 2 submissions | SUB-03..05 | ~1 day |

## Phase details

### Phase 1 — EDA + Data Quality

**Goal:** Understand the data deeply enough to design good features and trust the validation. Verify the holiday seasonality hypothesis that's central to our feature plan.

**Success criteria:**
1. All 3 parquet files loaded and a single EDA report generated (shape, dtype, head/tail, missingness per column)
2. Target distribution plotted — histogram on raw and log1p scale; skewness reported; log-transform decision documented
3. Holiday seasonality hypothesis tested: for customers with sufficient history, compare correlation of (Nov 2014–Jan 2015 count) vs target vs (correlation of any other 3-month window vs target)
4. Leakage scan: no transactions or financials row dated ≥ 2015-11-01
5. Join coverage audited: how many Train/Test customers are in each feature table; missing-coverage flagged
6. Simple lag-1 signal check: correlation of (Aug-Oct 2015 txn count) with target

### Phase 2 — Baseline + Submission Plumbing

**Goal:** Get on the leaderboard with a working end-to-end pipeline before any feature engineering. De-risk the submission format.

**Success criteria:**
1. Temporal holdout constructed: synthetic target = txns Aug-Sep-Oct 2015 reconstructed from txn table (for ALL customers, train + test); features built from history ≤ Jul 2015
2. Two baseline submissions:
   - **B1** — global mean of `Train.next_3m_txn_count` for every test customer
   - **B2** — per-customer carry-forward of their Aug-Oct 2015 reconstructed count
3. Submission generator function with assertions: non-negative, correct row count (3,584), correct column names; emits both raw-count and log1p-transformed CSVs
4. Local RMSLE evaluator wrapper validates both formats against synthetic targets
5. Both baselines submitted to Zindi; public LB position recorded for both
6. Nedbank registration completed (manual step for Sam)

### Phase 3 — Feature Engineering

**Goal:** Build a rich, interaction-aware feature matrix that lets a linear model capture non-linear signal.

**Success criteria:**
1. Per-customer transaction aggregates created: count, mean, median, std, sum, min, max — across 1m, 3m, 6m, 12m, all-time windows
2. Transaction-type breakdowns: count and amount per of 13 types, windowed
3. Debit/Credit ratios and signed-amount features
4. Trend slopes: month-over-month txn count change, last 3/6/12 months (using `np.polyfit` or simple slope)
5. Holiday-window history features (Nov-Jan of 2013-14 and 2014-15)
6. Balance dynamics: mean, std, min, max, last-known StatementBalance per customer
7. Demographics one-hot encoded with rare-category bucketing (cities especially); age computed from BirthDate, then BirthDate dropped
8. Financials aggregates: NetInterestIncome and NetInterestRevenue mean/std/sum per customer per product type
9. Hand-crafted interactions: 10–20 interactions with documented rationale (e.g. `income_bracket × txn_freq_3m` because high-income customers' baseline frequency scales differently)
10. **All identifier columns explicitly dropped via `df = df.drop(columns=[...])`** — UniqueID, AccountID, BirthDate, raw timestamps. Verified by asserting no string-typed columns remain in feature matrix.
11. **Multicollinearity pruning (closing step):** compute pairwise correlations on training set only. For each pair |corr(a,b)| > 0.95, drop whichever has lower |corr(feature, target)|. Document pruned features in `artifacts/models/feature_pruning.json`.
12. Feature matrix exported as parquet (or numpy) for reuse across modeling iterations

### Phase 4 — Lasso Modeling

**Goal:** Fit Lasso with greedy forward selection on log1p(target), tune alpha, submit.

**Success criteria:**
1. Greedy forward feature selection implemented; stopping rule = RMSE plateau on validation fold (no improvement for N consecutive features added)
2. Alpha tuned across grid (e.g. `np.logspace(-4, 0, 20)`) on temporal holdout
3. Selected feature ordering and coefficients logged to `artifacts/models/`
4. Stability check: rerun selection at neighbouring alphas; check overlap of top-K features
5. Refit on full train target (`Train.next_3m_txn_count`); test predictions generated
6. Predictions clipped to ≥ 0 (and possibly ≥ small_min); `expm1` applied to undo log transform
7. Submission generated in both formats; uploaded to Zindi
8. **Pivot trigger evaluated:** if val-RMSLE ≥ 0.10 worse than current top public LB → enter Phase 4b

### Phase 4b — LightGBM Pivot (conditional)

**Goal:** Run LightGBM on the same feature matrix as a fallback if Lasso ceiling is too low.

**Success criteria:**
1. LightGBM with reasonable defaults (objective=`regression`, log1p target, `learning_rate=0.05`, `num_leaves=63`, early stopping on val RMSLE)
2. Feature importance logged; selected features compared against Lasso selection
3. Submission generated and uploaded; public LB position recorded vs Lasso submission

### Phase 5 — Iteration, Error Analysis, Reproducibility

**Goal:** Squeeze remaining gains. Lock down a reproducible final notebook.

**Success criteria:**
1. Worst-case prediction errors analysed: largest residuals on val fold; what's special about those customers? New features added if patterns surface
2. Multi-window validation added (May-Jul 2015 + Aug-Oct 2015) for stability — only if val signal looked unstable in Phase 4
3. Final reproducibility notebook (`notebooks/final_pipeline.ipynb`) runs end-to-end with `seed=42` from raw parquet → submission CSV
4. Two best submissions selected for private LB scoring (one Lasso + best of Lasso/GBM, OR an ensemble)
5. Submission CSV validated against `evaluate.py` (raw counts) and against expected Zindi format (log1p)
6. README authored with how-to-reproduce instructions
