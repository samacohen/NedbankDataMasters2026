# Nedbank Transaction Volume Forecasting — Submission Notebook

Reproducible pipeline for the 12th-place submission (`E111_full_arp`,
public LB 0.37797).

## Files

- `nedbank_e111_pipeline.ipynb` — the full reproducible pipeline. Run top to bottom.
- `nedbank_e111_pipeline_executed.ipynb` — same notebook with execution outputs included (for review without running).
- `README.md` — this file.

## How to run

From the project root directory (the one containing `Train.csv`):

```bash
# Install dependencies (versions pinned in section 0 of the notebook)
pip install lightgbm==4.6.0 catboost==1.2.10 xgboost==3.2.0 \
            scikit-learn==1.8.0 pandas==3.0.2 numpy==2.4.4

# Launch Jupyter
jupyter notebook notebooks/nedbank_e111_pipeline.ipynb

# OR run the whole notebook headlessly
jupyter nbconvert --to notebook --execute notebooks/nedbank_e111_pipeline.ipynb \
        --ExecutePreprocessor.timeout=1800 --output executed.ipynb
```

The notebook auto-detects the project root by looking for `Train.csv` in the
working directory or one level up, so it works whether you run it from
the project root or from inside `notebooks/`.

## Required input files (in project root)

| File | Source |
|---|---|
| `Train.csv` | provided by Zindi |
| `Test.csv` | provided by Zindi |
| `demographics_clean.parquet` | provided by Zindi |
| `financials_features.parquet` | provided by Zindi |
| `transactions_features.parquet` | provided by Zindi |

## Outputs

After running, find the submission file at:

```
artifacts/submissions/E111_full_arp__log1p_zindi.csv
```

This is the file that produced the 12th-place private leaderboard score.

## Runtime

- **First run from raw data:** ~25-40 minutes total
  - Feature engineering (v1 + v2 + multi-window): ~10-15 min
  - AR(p) features: ~30 sec
  - 7 base models: ~10-15 min
  - Ensemble + submission: instant

- **Subsequent runs:** ~6-8 minutes (feature parquets are cached and skipped)

## Reproducibility

- All seeds fixed (`SEED = 42`, seed-bagged from 0..N-1)
- Library versions pinned at the top of section 0
- We verified the full chain re-runs byte-identical on the development
  machine (md5 hashes match)

If your library versions differ from the pinned versions, you may see tiny
floating-point differences in CatBoost and MLP outputs (multi-thread
reduction order is library-version-dependent). This typically affects the
submission by < 0.0001 RMSLE.

## Pipeline summary

```
raw data → v1 features → v2 enrichment → multi-window stack
                                              ↓
                                      AR(p) per-customer feature
                                              ↓
                ┌────────────┬───────────────┬──────────┐
                ↓            ↓               ↓          ↓
          v2 trio (3 GBMs)  MW trio (3 GBMs)  MW MLP (no AR(p))
                ↓            ↓               ↓
                └────── E111 ensemble ────────┘
                  (0.5·v2_trio + 0.5·mw_quad)
                              ↓
                        submission file
```

See section 7 of the notebook for the full ensemble formula and rationale.

## Why this approach worked (quick summary)

1. **3 different GBM architectures** (LightGBM, CatBoost, XGBoost) for
   library-level decorrelation
2. **Multi-window training** (4 historical 3-month windows stacked) for
   data-level decorrelation
3. **MLP** as the only non-tree model class for paradigm-level decorrelation
4. **AR(p) prediction as a feature** for the GBMs — gives trees access to
   recursive temporal extrapolation they can't construct from snapshot lags
5. **Balanced 0.5/0.5 ensemble structure** with zero free parameters —
   nothing to overfit to out-of-fold predictions

Section 7 of the notebook discusses each of these in depth, plus the
appendix documents what we tried that didn't work (calibration,
weight-tuning, etc.).
