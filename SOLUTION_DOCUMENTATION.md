# Nedbank Transaction Volume Forecasting — Solution Documentation

**Author:** samaco · **Submission ID:** `PzrNhzQ4` · **Final position:** 12th on private leaderboard

This document describes the modeling pipeline that produced the 12th-place
submission, organized for review.

---

## 1. Overview and objectives

### Problem statement

Predict `next_3m_txn_count` — the total number of transactions a banking
customer will make in the 3-month window **November 2015 through January 2026**
— for 3,584 held-out test customers, given:

- ~34 months of per-customer transaction history (2012-12-25 → 2015-10-31)
- Customer demographics
- Per-product, per-month financial records
- Train labels for 8,360 *other* customers (their `next_3m_txn_count` for the same window)

### Objective

Minimize **RMSLE** (Root Mean Squared Logarithmic Error) on the test set:

$$\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (\log(1 + \hat{y}_i) - \log(1 + y_i))^2}$$

The log transform means the metric penalizes *relative* error, so under-predicting
a 1000-txn customer by 200 is roughly the same as under-predicting a 10-txn
customer by 2.

### Outcome

| Metric | Value |
|---|---|
| Submission file | `E111_full_arp__log1p_zindi.csv` |
| Public leaderboard | **0.37797** |
| Private leaderboard | **12th place** (top-25 finals invitation) |

### Business framing

This forecast supports capacity planning at a customer level. Knowing which
customers will be high-volume in the coming quarter informs:

- IVR / call-center staffing
- Branch resourcing
- Backend infrastructure scaling for high-volume processors
- Targeted retention or upsell campaigns

A model error of RMSLE 0.378 means the per-customer prediction is, on
average, off by ~38% in log-space — useful for ranking customers by expected
volume even where the absolute count is uncertain.

---

## 2. Architecture

### Pipeline overview

```
+----------------------------+
|  RAW DATA (5 files)        |
|  - Train.csv               |
|  - Test.csv                |
|  - demographics.parquet    |
|  - financials.parquet      |
|  - transactions.parquet    |
+-------------+--------------+
              |
              v
+-----------------------------+        +------------------------------+
| Phase 3 — v1 base features  |        | Phase 7 — multi-window stack |
| (TXN aggs, demo, fin, INT)  |        | (4 cutoffs × ~10k cust each) |
| 397 features × 11,944 cust  |        | 42,659 stacked train rows     |
+--------------+--------------+        +---------------+--------------+
               |                                       |
               v                                       v
+----------------------------+         +-----------------------------+
| Phase 3c — v2 enrichment   |         | (multi-window v2 features)  |
| (batch, weekly, reversal,  |         | 466 features                 |
|  active days, ratios)      |         |                             |
| +66 features = 463 total   |         |                             |
+--------------+-------------+         +---------------+-------------+
               |                                       |
               +-------------- Phase 25 ---------------+
                              AR(p) per-customer
                              3-month forecast
                              (4 cutoffs × 11,944 cust)
                              +1 feature (arp_pred)
                                       |
       +-------------------------------+--------------------------------+
       |                               |                                |
       v                               v                                v
+--------------+               +--------------+                +---------------+
| v2 trio      |               | MW trio      |                | MW MLP        |
| L7arp LGBM   |               | L14arp LGBM  |                | L18 MLP       |
| L8arp CB     |               | L16arp CB    |                | (no arp_pred) |
| L10arp XGB   |               | L17arp XGB   |                |               |
+--------+-----+               +-------+------+                +-------+-------+
         |                             |                               |
         v                             v                               v
   v2_trio_arp = mean        mw_quad = mean(L14arp, L16arp, L17arp, L18)
                  \                 /
                   \               /
                    +-------------+
                    | E111 final  |
                    | 0.5*v2_trio |
                    | + 0.5*mw_qd |
                    +------+------+
                           |
                           v
                  +-----------------+
                  | Submission CSV  |
                  | log1p(preds)    |
                  +-----------------+
```

### Component summary

| Component | Library | Role |
|---|---|---|
| **Phase 3 feature builder** | pandas / numpy | Extract aggregates, demographics, financials, hand-crafted interactions |
| **Phase 3c enricher** | pandas / numpy | Add batch type, weekly recency, reversal, activity features |
| **Phase 7 multi-window stacker** | pandas / numpy | Replicate features at 4 historical cutoffs, stack into one training set |
| **Phase 25 AR(p) feature** | numpy (linalg.lstsq) | Per-customer recursive 3-month forecast using OLS on monthly counts |
| **6 GBMs** | LightGBM 4.6.0, CatBoost 1.2.10, XGBoost 3.2.0 | Each predicts log1p(`next_3m_txn_count`) using a different tree-growth strategy |
| **1 MLP** | scikit-learn 1.8.0 | 256→128→1 fully connected network; only non-tree model in the ensemble |
| **Ensemble combiner** | numpy | Balanced 0.5/0.5 cluster average — zero free parameters |

---

## 3. ETL process

### Extract

**Sources** (all provided by Zindi, loaded once at notebook start):

| File | Format | Rows | Date range |
|---|---|---|---|
| `Train.csv` | CSV | 8,360 | labels for Nov 2015 – Jan 2026 |
| `Test.csv` | CSV | 3,584 | UniqueID only |
| `demographics_clean.parquet` | parquet | 11,944 | static |
| `financials_features.parquet` | parquet | ~30k | per-customer × per-product × per-month |
| `transactions_features.parquet` | parquet | ~18M | 2012-12-25 → 2015-10-31 |

**Volume considerations:**
- Transactions parquet is ~140 MB / 18M rows — dominates memory at load
- Loaded once into memory; subsequent feature engineering filters by date
- No streaming / chunking required on a 16-core / 16+ GB workstation

**Frequency:** the competition is a one-shot prediction. For productionization,
new transaction data would arrive monthly and the entire ETL would re-run
end-of-month with a sliding cutoff.

### Transform

The transformation produces three feature matrices (cached as parquet between
runs):

#### 3.1 v1 base feature matrix (`real_features.parquet`)

For each of the 11,944 customers, with `history_end = 2015-10-31`:

| Feature group | Count | Description |
|---|---|---|
| `TXN-AGG` | ~50 | counts/sums/means/std over windows {1m, 2m, 3m, 6m, 12m, all} |
| `TXN-DC` | ~30 | debit vs credit splits per window + ratios |
| `TXN-MONTHLY` | 24 | per-month counts and amounts last 12 calendar months |
| `TXN-DYN` | ~10 | trend slopes, monthly CV, active months, days since last/first txn, tenure |
| `TXN-BAL` | 6 | statement-balance dynamics (mean, std, max, min, last, range) |
| `TXN-TYPE` | ~50 | per–transaction-type counts/amounts (13 types × all/3m/6m) + entropy |
| `DEMO` | ~200 | age (capped + flag), one-hot demographics, log-income |
| `FIN` | ~25 | per-product NII/NIR mean/sum/std + has-product flags + last NII/NIR |
| `INT` | 13 | hand-crafted interactions, each with a documented hypothesis |

**Total: 397 features.**

#### 3.2 v2 enrichment (`real_features_v2.parquet`)

Adds 66 features focused on fine-grained recency and behavioral mix:

- `BATCH-*` — 8 batch types × counts/amounts × all/3m/6m
- `WEEKLY` — per-week counts last 1/2/4/8/12/26 weeks
- `REVERSAL` — counts of reversed transactions by type
- `ACTIVITY` — active days per 1m/3m/6m/12m
- `RECENCY-RATIO` — 1m count vs 12m monthly average baseline
- `CONCENTRATION` — dominant + second-most type proportions
- `TIME-CONCENTRATION` — last week vs last 4 weeks, last 4 weeks vs 3 months

**Total: 463 features.**

#### 3.3 Multi-window stack (`multiwindow_train_v2.parquet`)

The single-cutoff approach trains the model to map "features at 2015-10-31"
→ "transactions in next 3 months". The multi-window stack repeats feature
extraction at 3 additional historical cutoffs and stacks the results:

| Cutoff | Target window | Source of label |
|---|---|---|
| 2015-01-31 | Feb-Apr 2015 | computed from raw transactions |
| 2015-04-30 | May-Jul 2015 | computed from raw transactions |
| 2015-07-31 | Aug-Oct 2015 | computed from raw transactions |
| 2015-10-31 | Nov 2015 - Jan 2026 | from `Train.csv` (only 8,360 train customers) |

After filtering customers with zero history (no signal), the stacked dataset
has **42,659 rows × 466 features** (the 463 v2 features plus `cutoff_month`,
`cutoff_year`, and `window_label`). The model now learns: "given features
ending at any cutoff, predict the next 3 months."

#### 3.4 Cleansing

Applied uniformly across all matrices:

- `±inf` → NaN → 0.0
- All non-key columns cast to `float64` for sklearn consistency
- Identifier columns (`AccountID`, `BirthDate`) explicitly dropped before save
- Assertion: no string/object columns leak through to modeling

#### 3.5 AR(p) feature

Per (customer, cutoff), fit OLS with lags 1, 2, 3, 12 on monthly transaction
counts and recursively forecast 3 months. Sum the 3 forecasts → `arp_pred`.

This is the single most-explainable feature added late in development. Trees
cannot construct recursive forecasts from snapshot lag features, so handing
this to them as one number is a clean way to add a functional form they
can't derive themselves.

Computed at all 4 multi-window cutoffs → stored in `arp_features.parquet`
keyed by (UniqueID, cutoff_year, cutoff_month).

### Load

All transformed features are persisted as parquet files in
`artifacts/features/`. Subsequent runs of the notebook detect existing
parquet files and skip rebuilding. This caching takes a fresh first run
from ~30-40 minutes down to ~12 minutes for re-runs.

| Output file | Shape | Size | Used by |
|---|---|---|---|
| `synthetic_features_v2.parquet` | 11,944 × 464 | ~17 MB | unused at modeling time (held-out validation only) |
| `real_features_v2.parquet` | 11,944 × 464 | ~17 MB | v2 trio (L7arp, L8arp, L10arp) |
| `multiwindow_train_v2.parquet` | 42,659 × 468 | ~39 MB | MW trio + MLP (L14arp, L16arp, L17arp, L18) |
| `multiwindow_test_v2.parquet` | 3,584 × 466 | ~4 MB | test prediction for MW models |
| `arp_features.parquet` | 47,776 × 4 | ~1 MB | merged into all GBM training |

No database / cloud storage is used. Reproducibility relies on the parquet
files being deterministic given the same input data and library versions.

---

## 4. Data modeling

### 4.1 Target transformation

The target `next_3m_txn_count` is a non-negative integer count with heavy
right-skew (median 102, mean 145, max ~3000). All models train on
`y = log1p(next_3m_txn_count)` and invert with `expm1` after prediction,
clipped to `[0, ∞)`.

This matches the metric (RMSLE applies log1p internally) and stabilizes
GBM and MLP optimization.

### 4.2 Base models

We train 7 base models in 3 architecture families:

#### LightGBM (L7arp on v2 features, L14arp on multi-window stack)

```python
{
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.015,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 30,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
}
```

Leaf-wise tree growth — finds sharp non-linearities. **7-seed bag.**

#### CatBoost (L8arp on v2, L16arp on multi-window)

```python
{
    "loss_function": "RMSE",
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "min_data_in_leaf": 20,
    "subsample": 0.85,
    "rsm": 0.85,
    "border_count": 254,
    "bootstrap_type": "Bernoulli",
}
```

Oblivious (symmetric) trees — every leaf at the same depth uses the same
split feature. More regularized than LightGBM. **5-seed bag.**

#### XGBoost (L10arp on v2, L17arp on multi-window)

```python
{
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
}
```

Level-wise growth with histograms. **5-seed bag.**

#### MLP (L18, multi-window only)

```python
{
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-3,                 # L2 regularization
    "batch_size": 256,
    "learning_rate_init": 1e-3,
    "max_iter": 200,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 20,
}
```

Preprocessing: `QuantileTransformer(output_distribution="normal", n_quantiles=1000)`.

The MLP is the only non-tree model — gives the ensemble paradigm-level
diversity. **5-seed bag.**

**Note:** the MLP **does not** receive the `arp_pred` feature. We tested
MLP-with-arp on the leaderboard (submission `E112_full7_arp`) and it
*hurt* the ensemble (LB 0.37860 vs E111's 0.37797). MLPs are sensitive
to redundant inputs in a way trees aren't — adding a feature that overlaps
existing ones (the AR(p) signal partially overlaps with monthly count
features) shifts the loss landscape and worsens the fit. So **only the 6
GBMs see `arp_pred`.**

### 4.3 Training procedure (every base model)

Two-stage:

**Stage 1 — sentinel split for `best_iter`:**
- v2 trio: random 80/20 of the 8,360 train customers
- MW trio + MLP: hold out the 2015-10 cutoff rows from the multi-window
  stack (this gives an LB-like validation signal — features are at the
  same cutoff as the actual test, with real `Train.csv` labels)
- Train with early stopping (200-250 rounds patience)
- Record `best_iter`

**Stage 2 — multi-seed bagging on full train data:**
- Refit each model on **all** training rows for `best_iter * 1.05` iterations
- Repeat for 5 (CatBoost/XGBoost) or 7 (LightGBM) different `seed` values
- Average test predictions

**Why this recipe and not 5-fold CV:**
We tested 5-fold cross-validation with fold averaging — it lost ~0.01 on
the leaderboard versus multi-seed full-train. The data is small enough
(~8k train customers) that holding out folds for validation costs more
in training data than it gains in honest val signal. **More training data
> better validation signal.**

### 4.4 Validation strategy

Two distinct validation signals:

1. **Sentinel val (random 80/20):** noisy estimate (~0.005-0.01 vs LB).
   Used as a sanity check that training converged, not as a tuning target.

2. **Multi-window 2015-10 holdout:** for MW models, the 2015-10 cutoff
   rows are held out from sentinel training. This is the most LB-like
   signal we have because the val features are at the same cutoff as test.

**The most important learning:** out-of-fold validation overfits.
We measured that any 0.001 OOF improvement translated to **+0.0005 to
−0.005** on the leaderboard. Optimizing OOF was actively harmful.
Consequence: we use no OOF-driven tuning anywhere in the final pipeline.

### 4.5 Ensemble

```
E111 = 0.5 × v2_trio_arp + 0.5 × mw_quad
v2_trio_arp = (L7arp + L8arp + L10arp) / 3
mw_quad     = (L14arp + L16arp + L17arp + L18) / 4
```

**Why 0.5/0.5 fixed weights and not learned weights:**

We extensively tested learnable ensemble weights — Nelder-Mead optimization
on OOF, per-model isotonic calibration, Ridge stacking — and **all of them
lost on the leaderboard**. Same OOF→LB transfer problem: any weights
fitted to 8,360 train customers' OOF transferred poorly to the 3,584 test
customers. The two populations are structurally different enough that
"optimal-on-OOF" weights are biased toward train-set noise.

The fix: **use ensemble structures with zero free parameters.** A balanced
mean has nothing to learn, so there is nothing to overfit.

**Why two clusters (and not one 7-way average):**

The v2 trio is highly internally correlated (Pearson 0.997+ within trio).
The multi-window quad has more diversity because:
- Multi-window models train on different *data* than v2 (4 stacked cutoffs)
- The MLP brings paradigm-level diversity (Pearson ~0.97 vs the GBMs)

A flat 7-way average would over-weight the redundant v2 trio. Putting them
in their own cluster and assigning each cluster a fixed 0.5 weight balances
the diversity contribution.

---

## 5. Inference

### 5.1 Inference flow

The submission is a one-shot batch inference for the 3,584 test customers
at the cutoff date 2015-10-31:

1. **Feature extraction.** Build v2 features at cutoff 2015-10-31 for the
   3,584 test customers. (Same feature definitions as training.)
2. **AR(p) augmentation.** Append `arp_pred` column to the v2 and
   multi-window feature matrices.
3. **Per-model prediction.** Each of the 7 base models produces a
   3,584-element prediction vector (in log1p-space, clipped to ≥ 0,
   then inverted via `expm1`).
4. **Ensemble combination.** Apply the 0.5/0.5 cluster average.
5. **Output transformation.** Apply `log1p` to the raw predictions
   (Zindi-format requirement) and write `UniqueID, next_3m_txn_count` CSV.

### 5.2 Input format

The notebook reads test customer IDs from `Test.csv` (3,584 rows). It
assumes:

- All test customers exist in `transactions_features.parquet`,
  `demographics_clean.parquet`, and `financials_features.parquet`
- Transaction data ends at 2015-10-31 (no future leakage)
- Asserted at load time

### 5.3 Output format

Two formats written for every submission:

1. `<name>__raw_local.csv` — `UniqueID, next_3m_txn_count` with raw counts.
   For local scoring with the provided `evaluate.py` (which applies log1p
   internally before computing RMSE).

2. `<name>__log1p_zindi.csv` — `UniqueID, next_3m_txn_count` with
   `log1p(prediction)` values. This is the Zindi platform format. The
   competition scoring applies RMSE directly to these values, so we
   pre-transform to align with the metric.

Pre-write assertions ensure:

- Row count exactly equals `EXPECTED_TEST_ROWS = 3584`
- `set(submission.UniqueID) == set(Test.csv.UniqueID)` (no missing or extra)
- All predictions non-negative
- No NaN values
- No duplicate UniqueIDs

### 5.4 Updating with new data

If new transaction data became available (e.g., monthly batch update):

1. Refresh raw inputs (`transactions_features.parquet`, etc.)
2. Delete cached parquets in `artifacts/features/` to force feature
   rebuild at the new cutoff
3. Re-run the notebook end-to-end
4. Same pipeline produces predictions for the next 3-month window

There is no model versioning or hot-deploy infrastructure — this is a
batch-prediction pipeline that re-runs from scratch per inference cycle.

### 5.5 Retraining strategy

Same procedure as initial training. Because all seeds are fixed and the
recipe is deterministic, re-runs with the same data and library versions
produce byte-identical outputs (verified end-to-end in the notebook's
self-verification cell).

For a regular retraining cadence we would recommend monthly: each new
month of transactions extends the training history by ~1.5 million rows
and provides a new "predict the next 3 months" training window for the
multi-window stack.

---

## 6. Run time

Measured on a 16-core x86_64 Linux workstation with the pinned library
versions, with feature parquets cached.

| Phase | Cell | Wall time |
|---|---|---|
| 0 — imports + helpers | 2-5 | ~1 s |
| 1 — data loading | 7 | ~7 s |
| 2 — v1 features (cached, skipped) | 10 | < 1 s |
| 3 — v2 enrichment (cached, skipped) | 13 | < 1 s |
| 4 — multi-window stack (cached, skipped) | 16 | < 1 s |
| 5 — AR(p) features (cached, skipped) | 19 | < 1 s |
| 6 — training utilities | 21-22 | < 1 s |
| 6a.1 — L7arp LightGBM v2 (7 seeds) | 25 | **28.6 s** |
| 6a.2 — L8arp CatBoost v2 (5 seeds) | 26 | **48.4 s** |
| 6a.3 — L10arp XGBoost v2 (5 seeds) | 27 | **31.2 s** |
| 6b.1 — L14arp LightGBM MW (7 seeds) | 30 | **73.8 s** |
| 6b.2 — L16arp CatBoost MW (5 seeds) | 31 | **71.2 s** |
| 6b.3 — L17arp XGBoost MW (5 seeds) | 32 | **53.8 s** |
| 6c — L18 MLP MW (5 seeds) | 34 | **381.5 s** |
| 7 — E111 ensemble | 36 | < 1 s |
| 8 — submission file | 38 | < 1 s |
| 9 — self-verification | 40 | < 1 s |
| **Total (cached)** |  | **697 s ≈ 11.6 min** |

For a fresh first run from raw data (no caches), add:

| Phase | Estimated wall time |
|---|---|
| v1 feature build at 2 cutoffs (Phase 3) | ~6-10 min |
| v2 enrichment at 2 cutoffs (Phase 3c) | ~2-4 min |
| v1+v2 build at 2 missing multi-window cutoffs (Phase 7) | ~8-15 min |
| AR(p) at 4 cutoffs (Phase 25) | ~25 s |
| Stack assembly | ~5 s |

**Estimated fresh first run: ~30-40 min total.**

---

## 7. Performance metrics

### 7.1 Primary metric

**RMSLE** (Root Mean Squared Logarithmic Error) on `next_3m_txn_count`.

### 7.2 Leaderboard scores

| Submission | Public LB | Private LB | Selected |
|---|---|---|---|
| `E111_full_arp__log1p_zindi.csv` | **0.37797** | (12th place — score per Zindi page) | ✅ Yes (submission ID `PzrNhzQ4`) |

For context, the best non-AR(p) baseline reached 0.37832, so the AR(p)
feature contribution was approximately +0.00035 in absolute LB delta.

### 7.3 Other metrics tracked during development

- **Pearson correlation between base models** — used to verify ensemble
  diversity. Within the v2 trio: 0.997+ (highly correlated, expected since
  all three see the same data); MW vs v2: 0.96-0.99; MLP vs GBMs: 0.97-0.98.
  These cross-correlations are what make the 0.5/0.5 ensemble effective.

- **Bagged in-bag validation RMSLE** — a sanity proxy for model
  convergence. Reported in cell outputs.

- **Multi-window 2015-10 holdout RMSLE** — for MW models, this is the
  most LB-like single number we can compute. Roughly 0.005-0.010 below
  the LB score (sentinel split overfits slightly).

---

## 8. Error handling and logging

### 8.1 Defensive assertions

The pipeline asserts critical invariants at each phase boundary:

| Phase | Assertion |
|---|---|
| Data loading | `set(train_ids).isdisjoint(set(test_ids))` (no overlap) |
| Data loading | All customers exist in `demo`, `txn`, `fin` |
| Feature build | No string/object columns leak through (fail-fast on identifier leakage) |
| Feature build | `±inf → NaN → 0.0` cleanup applied uniformly |
| Multi-window | Train and test feature column lists align exactly |
| MLP training | `test_pred_avg.std() > 1.0` (catches collapse/degeneration) |
| Submission | Row count exactly 3,584 |
| Submission | UniqueIDs match `Test.csv` exactly (no missing/extra) |
| Submission | All predictions non-negative |
| Submission | No NaN values |
| Submission | No duplicate UniqueIDs |
| Self-verification | Submission MD5 / numeric values match cached reference |

### 8.2 Logging

Each phase prints a banner header and a structured summary (shape, key
stats, val metrics, prediction stats). The notebook output (visible in
`nedbank_e111_pipeline_executed.ipynb`) is the run log.

Cell-level execution metadata (start/end timestamps, exit status) is
captured by Jupyter and visible in the notebook JSON.

### 8.3 What can go wrong

| Failure mode | Symptom | Mitigation |
|---|---|---|
| Library version drift | tiny floating-point differences in CatBoost / MLP outputs | versions pinned in `requirements.txt`; differences are < 10⁻¹⁵ at submission level (Zindi score impact zero) |
| Missing input file | FileNotFoundError on load | the notebook's `_find_root()` looks for `Train.csv` in cwd or one level up; clear error message |
| Partial corruption of cached parquet | downstream model gets wrong shape | each cached parquet has a shape assertion; manual fix is to delete the file and re-run |
| OOM on transaction load | kernel killed at notebook start | needs at least 8 GB free; transaction parquet is the largest single allocation |
| Multi-thread float-add nondeterminism | <10⁻¹⁵ value differences across runs | acceptable; 3512 / 3584 rows are exactly identical, 72 differ at machine epsilon |

---

## 9. Maintenance and monitoring

### 9.1 Refreshing the model with new data

```bash
# 1. Place new raw data files in the project root
# 2. Force feature rebuild
rm artifacts/features/*.parquet artifacts/models/*.json

# 3. Re-run the notebook end-to-end
jupyter nbconvert --to notebook --execute \
        notebooks/nedbank_e111_pipeline.ipynb \
        --ExecutePreprocessor.timeout=3600 \
        --output executed.ipynb
```

The pipeline is idempotent — re-running with identical data + library
versions produces byte-identical outputs. Re-running with new data
produces a new model fit using exactly the same recipe.

### 9.2 Scaling considerations

| Dimension | Current | Scaling path |
|---|---|---|
| Customers | 11,944 | linear in feature build, linear-to-quadratic in tree training; tested up to ~50k without modification |
| Transaction rows | ~18M | linear in feature build; pandas groupby is the bottleneck — would need Dask or DuckDB at >100M |
| Cutoff windows | 4 | each adds ~10k training rows and one feature-build pass; cost scales linearly |
| Base models | 7 | adding a model requires retraining + ensemble re-derivation; runtime cost is per-model |
| Test customers | 3,584 | inference is constant-time per customer per model; trivial to scale to 100k+ |

### 9.3 Monitoring suggestions

In production, monitor:

- **Feature drift** — distribution of `txn_count_3m`, `arp_pred`, monthly
  counts. If these shift materially (e.g., a regulatory change drops 30%
  of transactions), retrain immediately.
- **Prediction drift** — pred mean / median / max per inference batch.
  Sudden shifts indicate either upstream feature drift or data corruption.
- **Library version pinning** — verify `requirements.txt` versions match
  the environment at every retraining job. CatBoost in particular has
  been observed to produce slightly different numeric outputs across
  minor versions.
- **Backfill validation** — after each retraining, run inference on a
  recent month's known target and compare RMSLE to the deployed model's
  historical performance. If new RMSLE is more than 10% worse, hold
  rollout.

### 9.4 Known limitations

1. **Cold-start customers.** Customers with zero pre-cutoff transactions
   are filtered from training. Inference doesn't filter — they get
   default predictions which may be biased. In production we'd add an
   explicit cold-start branch (predict from demographics only).
2. **Holiday seasonality is implicit.** We tested explicit holiday flags
   and they got 0.1% feature importance — the model already learns
   November/December seasonality from per-month count features. If
   prediction windows shift to non-Nov-Jan periods, holiday handling
   may need explicit treatment.
3. **No model versioning infrastructure.** This is a one-shot competition
   submission. Productionizing would need MLflow / Sagemaker Model
   Registry / equivalent.
4. **Test population shift.** The OOF→LB overfit tax we observed
   suggests train and test customers are structurally different. In
   production we'd want to:
   - Stratify retraining samples to match the inference customer
     distribution
   - Track per-segment performance metrics (e.g., low-income vs
     high-income, retail vs commercial) rather than aggregate RMSLE only

---

## Appendix A: Major dead-ends documented for transparency

These were tested during development but did **not** improve the
leaderboard score. Documenting them so reviewers see the full decision
space.

| Idea | LB delta | Reason it failed |
|---|---|---|
| Per-model isotonic calibration on OOF | -0.0007 | OOF→LB overfit tax |
| Nelder-Mead ensemble weight optimization on OOF | -0.0009 | Same — fit to train-set noise |
| Ridge meta-stacker | ≈ 0 | Ties simple averaging when base models are 0.997+ correlated |
| AR(p) per-customer **as standalone ensemble member** at 5–10% weight | -0.0001 to -0.0006 | Standalone RMSLE 0.636 too high — bias dominates the variance reduction |
| ExtraTrees on multi-window stack | ≈ 0 | 0.993 corr with E27 — same DATA, similar inductive bias |
| LGBM on demographics+financials only | -0.006 | Decorrelated (Pearson 0.83) but standalone too weak; bias dominates |
| Per-month target decomposition (m1, m2, m3) | gated out before submission | Q_LGBM was 0.99856 corr with regular MW LGBM — trees implicitly decompose internally |
| MLP with `arp_pred` (E112) | -0.0006 | MLPs sensitive to redundant inputs — different from trees |
| Hyperparameter-diverse LGBMs (deep+fast / shallow+slow / DART) | ≈ 0 | All 0.997+ corr — data dominates within LGBM family |
| v3 feature additions (kurtosis, skew, 3-way interactions) | -0.002 to -0.003 | More features ≠ better; v3 stats unstable for low-activity customers |
| Holiday/seasonal explicit flags | ≈ 0 | 0.1% importance — model already knows from per-month features |
| Aggregation function tweaks (median, trimmed mean, geometric mean) | -0.001 | Arithmetic mean is right for our prediction calibration |

The unifying lesson across these dead-ends: **adding information through
features (the AR(p) win) is much more reliable than reshuffling existing
ensemble weights or aggregating differently**. Anything tuned on
out-of-fold predictions overfits.

---

## Appendix B: Why the AR(p) feature was the late-stage win

We had been at LB ~0.37832 for several iterations when the AR(p) feature
brought us to LB 0.37797.

Earlier, we tested AR(p) **as a standalone model** and **as a low-weight
ensemble member** — both lost on the LB. The reason: AR(p) standalone has
RMSLE 0.636, much weaker than the 0.378 GBM ensemble. Adding any
positive-weight component with that much bias outweighs the variance
reduction from its decorrelation.

But as a **feature**, the bias problem disappears. The GBM uses
`arp_pred` only at splits where it provides information gain, and ignores
it elsewhere. **Worst case:** trees ignore the feature ⇒ ensemble = previous
best. **Best case:** trees use it where it adds information ⇒ ensemble
improves. This is the asymmetric-bet shape that made it worth submitting.

Why GBMs benefit but the MLP didn't: trees split axis-aligned and only
on features that reduce loss locally; redundant features cost nothing.
MLPs do continuous dot-product transformations across all inputs;
redundant features change the loss landscape and worsen the fit.

---

## Appendix C: File inventory

After a successful run, the relevant artifacts are:

```
notebooks/
├── nedbank_e111_pipeline.ipynb              # the executable notebook (run this)
├── nedbank_e111_pipeline_executed.ipynb     # same notebook with outputs (for review)
└── README.md                                # quick start guide

artifacts/
├── features/
│   ├── synthetic_features.parquet           # v1 base @ 2015-07-31
│   ├── real_features.parquet                # v1 base @ 2015-10-31
│   ├── synthetic_features_v2.parquet        # v1 + enrichment @ 2015-07-31
│   ├── real_features_v2.parquet             # v1 + enrichment @ 2015-10-31
│   ├── features_v2_2015_01.parquet          # v2 features @ 2015-01-31 (multi-window)
│   ├── features_v2_2015_04.parquet          # v2 features @ 2015-04-30 (multi-window)
│   ├── multiwindow_train_v2.parquet         # 4-cutoff stacked training set
│   ├── multiwindow_test_v2.parquet          # test features @ 2015-10-31
│   └── arp_features.parquet                 # AR(p) per (customer, cutoff)
└── submissions/
    ├── E111_full_arp__raw_local.csv         # raw counts (for local evaluate.py)
    └── E111_full_arp__log1p_zindi.csv       # log1p format (for Zindi upload)

requirements.txt                              # pinned library versions
SOLUTION_DOCUMENTATION.md                     # this file
```
