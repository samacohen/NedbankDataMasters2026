# Nedbank Transaction Volume Forecasting Challenge — Project Guide

This is a Zindi competition. See `.planning/PROJECT.md` for full context.

## Critical rules — apply to ALL pipeline code

1. **DROP IDENTIFIERS BEFORE MODELING.** UniqueID, AccountID, BirthDate, and any raw timestamp columns must be explicitly dropped via `df = df.drop(columns=[...])` (NOT `df.drop(columns=[...])` — that does nothing silently). After dropping, assert that no string/object columns and no high-cardinality numeric IDs remain in the feature matrix.

2. **SUBMISSION FORMAT — TWO PATHS:**
   - **Zindi platform:** submit `np.log1p(predictions)` with column `next_3m_txn_count`. Zindi applies RMSE on what you give them.
   - **Local `evaluate.py`:** submit raw counts with column `next_3m_txn_count`. Script applies `log1p` itself.
   - Submission generator must produce BOTH and assert non-negative, no NaN, correct row count (3,584), correct columns.

3. **NO LEAKAGE.** No transaction or financials row dated ≥ 2015-11-01 may appear in features (the prediction window is Nov 2015 – Jan 2016). Verify per-feature.

4. **VALIDATION ALWAYS RESPECTS THE FEATURE-CUTOFF.** When using the synthetic Aug-Oct 2015 holdout target, features for that fold are built from history ≤ Jul 2015 only. No peeking.

5. **REPRODUCIBILITY.** All randomness uses `seed=42`. Final notebook must run end-to-end with the seed and produce the submission CSV.

## Sam's known blind spots — guard rails in this codebase

- `df.drop()` without reassignment → does nothing silently. Always `df = df.drop(...)` or `inplace=True` (we'll prefer the former).
- `roc_auc_score` with hard predictions → use `predict_proba`. (Less relevant here — regression — but applies if we add a classification branch.)
- `metric(y_pred, y_true)` reversed → should be `(y_true, y_pred)`. Always positional-check.
- Mean imputation as default → consider sentinel, median, or "unknown" bucket per column.
- Test imputation using test's own mean → must use train's stats.

## Project structure

```
nedbank/
├── .planning/             # GSD planning docs
├── scripts/               # Pipeline scripts (.py)
├── notebooks/             # Exploratory + final reproducibility notebook
├── artifacts/
│   ├── eda/               # EDA outputs (plots, summaries) — committed
│   ├── models/            # Fitted models, feature lists — committed (small) / gitignored (large)
│   └── submissions/       # Submission CSVs — gitignored
├── *.parquet              # Competition data — gitignored
├── Train.csv, Test.csv    # Competition labels/IDs — committed
└── evaluate.py            # Provided local scorer
```

## GSD workflow

This project uses Get Shit Done planning. Phases are in `.planning/ROADMAP.md`. Current phase tracked in `.planning/STATE.md`.

Available commands: `/gsd-discuss-phase N`, `/gsd-plan-phase N`, `/gsd-execute-phase N`, `/gsd-progress`.

Given the 3-day budget, we're running streamlined: skipping codebase mapping, skipping per-phase research agents, skipping the verifier loop. Plan-checker runs to catch gaps before execution.
