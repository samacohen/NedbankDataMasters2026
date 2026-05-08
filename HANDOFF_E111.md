# Handoff — AR(p)-as-feature run

## What I built while you were out

Implemented Idea 7 (AR(p) as feature, not standalone model) end-to-end:

1. `scripts/25_arp_features.py` — computes AR(p) per-customer 3-month forecast
   at all 4 multi-window cutoffs (Jan/Apr/Jul/Oct 2015). Writes
   `artifacts/features/arp_features.parquet`. (5s/cutoff, 47,776 rows total.)
2. `scripts/26_v2_trio_arp.py` — retrains L7/L8/L10 with `arp_pred` added.
   Outputs L7arp/L8arp/L10arp. (1.5 min wall.)
3. `scripts/27_mw_trio_arp.py` — retrains L14/L16/L17 with cutoff-matched
   `arp_pred`. Outputs L14arp/L16arp/L17arp. (2.7 min wall.)
4. `scripts/28_ensemble_e27_arp.py` — builds two candidates that mirror the
   E27 structure exactly (no free parameters → no overfitting risk):
   - **E110_partial_arp** : v2 trio swapped to AR(p), MW unchanged
   - **E111_full_arp**    : v2 trio AND MW trio swapped to AR(p) (6 of 7
     base models). MLP stays cached because retraining it risks destabilising
     the only model class with 0.974 decorrelation, and the upside is small.

## What the diagnostics say

`arp_pred` got real but small feature importance per model:

| Model        | arp_pred gain % | sentinel val (vs cached) |
|--------------|----------------:|-------------------------:|
| LGBM v2      | 2.08%           | 0.37725 (≈ cached)       |
| CatBoost v2  | 3.17%           | 0.38256 (≈ cached)       |
| XGBoost v2   | 0.59%           | 0.37888 (≈ cached)       |
| LGBM-MW      | 0.55%           | 0.38484 (cached 0.38460) |
| CatBoost-MW  | 2.44%           | 0.38497                  |
| XGBoost-MW   | 0.13%           | 0.38741                  |

Pearson vs cached non-arp versions: all 0.999+. The feature is used but the
resulting predictions barely shift.

In log space (RMSLE-relevant):
- E110 vs E27: RMSE = 0.01460 per customer
- E111 vs E27: RMSE = 0.01918 per customer
- E111 shifts 47% up / 53% down — looks roughly random, not biased

This means the LB delta will likely be in the ±0.0005 to ±0.002 range, not
±0.005+. AR(p) is **redundant with the existing v2 features** (which encode
36+ months of monthly txn counts). The recursive AR forecast captures
similar info to what trees already extract from `m1`/`m3`/`m12` lags.

## Recommended action

**Submit E111 only** today. Reasoning:
- E111 is the bigger swing (more AR(p) flowing through). If AR(p)-as-feature
  has any real signal, E111 will show it more than E110.
- E110 is essentially a 50% diluted E111 — submitting both is redundant.
- If E111 wins → AR(p) feature path is alive, retest with MLP retrain too.
- If E111 ties or loses → AR(p) feature path is dead, move to a different
  Open Angle (per-month decomposition or pseudo-labeling) for tomorrow.

Submission path:
```
artifacts/submissions/E111_full_arp__log1p_zindi.csv
```

If you want to be more conservative, E110 is also there. **But do not submit
both** — they will move together (E110 is structurally between E27 and E111).

## What's NOT a candidate

- AR(p) imp is small — don't expect a big win
- Predictions are 0.999+ corr vs E27 — barely any structural change
- This is an asymmetric bet: ~30% chance of meaningful improvement,
  ~50% chance of tie (within ±0.0003), ~20% chance of small loss

## If E111 wins

Ideas to push harder:
1. Add MLP retrain too (script 11_mlp_multiwindow.py + arp_pred)
2. Try AR(p) with longer lags (24, 36 months) for richer signal
3. Try other temporal features as inputs: last-12-month linear trend slope,
   exponential moving average residual, etc.

## If E111 loses

AR(p)-as-feature is dead. Next angle from CLAUDE.md "Open angles":
- **Per-month target decomposition** (Idea 1) — biggest theoretical
  decorrelation. Train m1/m2/m3 submodels, sum predictions.
- **Pseudo-labeling with E27** (Idea 5) — directly attacks OOF→LB transfer.

## Quota status

- Per CLAUDE.md: **5 of 10 used today (5 left)**, plus 10 fresh tomorrow
  and the day after, comp closes 2026-05-03.
- E111 costs 1 of those 5. Plenty of buffer.

## Files added (no existing files modified)

```
scripts/25_arp_features.py
scripts/26_v2_trio_arp.py
scripts/27_mw_trio_arp.py
scripts/28_ensemble_e27_arp.py
artifacts/features/arp_features.parquet
artifacts/models/v2_trio_arp.json
artifacts/models/mw_trio_arp.json
artifacts/models/ensemble_arp.json
artifacts/models/{lgbm,catboost,xgboost}_v2_arp_test_preds.csv
artifacts/models/{lgbm,catboost,xgboost}_mw_arp_test_preds.csv
artifacts/submissions/L{7,8,10,14,16,17}arp_*__{raw_local,log1p_zindi}.csv
artifacts/submissions/E110_partial_arp__{raw_local,log1p_zindi}.csv
artifacts/submissions/E111_full_arp__{raw_local,log1p_zindi}.csv
```

No existing artifacts touched. Original E27 files intact.
