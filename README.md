# Nedbank Transaction Volume Forecasting — Submission Package

**Author:** samaco · **Submission ID:** `PzrNhzQ4` · **Final position:** 12th on private leaderboard

This is the code-review submission for the Zindi Nedbank Transaction
Volume Forecasting Challenge.

---

## What's in this submission

```
.
├── README.md                         # this file (start here)
├── SOLUTION_DOCUMENTATION.md         # full writeup organized per Zindi's checklist
├── requirements.txt                  # pinned library versions
├── notebooks/
│   ├── nedbank_e111_pipeline.ipynb           # the executable pipeline
│   ├── nedbank_e111_pipeline_executed.ipynb  # same notebook with execution outputs
│   └── README.md                              # notebook-specific quickstart
└── artifacts/
    ├── features/                     # cached feature parquets (re-runs skip rebuild)
    └── submissions/
        └── E111_full_arp__log1p_zindi.csv    # ← THE 12TH-PLACE SUBMISSION FILE
```

**Reviewers wanting the full methodology:** read `SOLUTION_DOCUMENTATION.md`.
It is organized exactly per the Zindi documentation checklist (Overview /
Architecture / ETL / Data Modeling / Inference / Run Time / Performance
Metrics / Error Handling / Maintenance) and discusses every major design
decision and several confirmed dead-ends.

**Reviewers wanting to reproduce:** see "How to reproduce" below.

---

## How to reproduce

### 1. Set up environment

```bash
# Python 3.11 strongly recommended — pinned versions tested with 3.11.13
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Place raw input files in this directory

| File | Provided by |
|---|---|
| `Train.csv` | Zindi |
| `Test.csv` | Zindi |
| `demographics_clean.parquet` | Zindi |
| `financials_features.parquet` | Zindi |
| `transactions_features.parquet` | Zindi |

### 3. Run the notebook

```bash
# Option A — interactive
jupyter notebook notebooks/nedbank_e111_pipeline.ipynb

# Option B — headless end-to-end execution (recommended for review)
jupyter nbconvert --to notebook --execute \
        notebooks/nedbank_e111_pipeline.ipynb \
        --ExecutePreprocessor.timeout=3600 \
        --output nedbank_e111_pipeline_executed.ipynb
```

The notebook auto-detects the project root by looking for `Train.csv` in
the working directory or one level up.

### 4. Verify the output

The submission file appears at
`artifacts/submissions/E111_full_arp__log1p_zindi.csv`.
This is the file that scored 12th on the private leaderboard.

The notebook's final cell self-verifies that the regenerated submission
matches the cached reference (numerically identical to ~10⁻¹⁵).

---

## Runtime expectations

- **First run from raw data:** ~25-40 min total
- **Subsequent runs (feature caches present):** ~12 min
- See section 6 of `SOLUTION_DOCUMENTATION.md` for cell-by-cell timings

---

## Approach in one paragraph

E111 is a balanced 0.5/0.5 average of two clusters: a v2 trio (LightGBM +
CatBoost + XGBoost trained on a 463-feature single-cutoff matrix) and a
multi-window quad (LightGBM + CatBoost + XGBoost trained on a 4-cutoff
stacked dataset, plus an MLP for paradigm diversity). The 6 GBMs each
receive an additional `arp_pred` feature: a per-customer 3-month forecast
from an OLS autoregression on monthly counts. The MLP intentionally does
not use `arp_pred` (we tested this and it hurt LB). All seeds are fixed,
all multi-seed bagging happens on full training data, and the ensemble has
zero learned weights — anything tuned on out-of-fold predictions
demonstrably overfits on this dataset (see SOLUTION_DOCUMENTATION.md
section 4.4 and Appendix A).

Public LB: **0.37797**. Private LB: **12th place**.

---

## Where to read deeper

| Topic | Where |
|---|---|
| Full methodology (Zindi format) | `SOLUTION_DOCUMENTATION.md` |
| Executable code with WHY comments | `notebooks/nedbank_e111_pipeline.ipynb` |
| Library versions | `requirements.txt` |
| Cell-by-cell run times | `SOLUTION_DOCUMENTATION.md` §6 |
| Why we don't use OOF-tuned weights | `SOLUTION_DOCUMENTATION.md` §4.4 + §4.5 |
| Why MLP doesn't get `arp_pred` | `SOLUTION_DOCUMENTATION.md` §4.2 (last paragraph) |
| Confirmed dead-ends (so reviewers see the full decision space) | `SOLUTION_DOCUMENTATION.md` Appendix A |
