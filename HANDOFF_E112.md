# Handoff — E112 (full 7-model AR(p) ensemble)

## What I added on top of E111

Retrained the MLP-MW with `arp_pred` (script `29_mlp_mw_arp.py`) and rebuilt
the ensemble script (28) to also produce E112 = E27 with **all 7** base
models swapped to AR(p)-augmented versions.

E112 = 0.5·(L7arp + L8arp + L10arp)/3 + 0.5·(L14arp + L16arp + L17arp + L18arp)/4

Same balanced 0.5/0.5 structural weights as E27 — zero free parameters,
zero OOF tuning, no overfit risk. The only change vs E111 is L18 (MLP)
swapped to its AR(p) version.

## Diagnostics

| Pair             | Pearson | RMSE in log-space (RMSLE proxy) | Notes                                     |
|------------------|--------:|--------------------------------:|-------------------------------------------|
| E111 vs E27      | 0.99983 | 0.01918                         | LB result: +0.00035 (E27 0.37832 → 0.37797) |
| E112 vs E27      | 0.99977 | 0.02249                         | Slightly bigger total shift               |
| E112 vs E111     | 0.99993 | 0.00926                         | Pure MLP-swap contribution                |

The MLP-swap shift (E112 - E111) is ~half the magnitude of the v2+MW-swap
shift (E111 - E27). This is consistent with MLP being 1/7 of the ensemble
weight rather than 6/7.

L18arp vs L18 cached: Pearson 0.99618 (lower than the GBMs' 0.999) —
some of that is genuine MLP-with-arp signal, some is normal MLP seed
variance. The arp_pred fed through the MLP comes out shaped slightly
different from the GBM versions, which is the kind of paradigm-diversity
we usually want.

## Expected LB outcome

This is a smaller bet than E111 was. The MLP carries 1/8 of the total
ensemble weight (1 of 4 in MW quad × 0.5 weight), so the AR(p) signal
flowing through it has at most 1/8 the leverage that the GBM swaps did.

Realistic delta vs E111:
- ~50% chance: tie (within ±0.00005)
- ~30% chance: small win (+0.00005 to +0.00015)
- ~20% chance: small loss (-0.0001 to -0.0003) — MLP responding
  differently to AR(p) than GBMs did

Worst-case LB: ~0.3782, still well inside top-25.

## Recommended action

**Submit `E112_full7_arp__log1p_zindi.csv`** — costs 1 quota, expected
to be at-or-better than E111. The asymmetric-bet logic still holds:
floor is roughly E111 (since predictions are 0.99993 correlated), ceiling
is meaningfully better.

If it ties E111: AR(p)-as-feature is fully exhausted. Move to a different
angle for tomorrow.
If it wins: marginal but real, and we have all-7 AR(p) baseline to
build on (e.g., extended temporal features as the next layer).

## Status snapshot

| Submission           | LB        | Vs E27       |
|----------------------|----------:|-------------:|
| E27_balanced_w_mlp   | 0.37832   | (baseline)   |
| E111_full_arp        | 0.37797   | **−0.00035** |
| E112_full7_arp       | TBD       | TBD          |

Top-25 cutoff: 0.379. Buffer at E111: 0.00103.

## Files added (no existing files modified)

```
scripts/29_mlp_mw_arp.py
scripts/28_ensemble_e27_arp.py  (extended, not replaced — still produces E110/E111)
artifacts/models/mlp_mw_arp.json
artifacts/models/mlp_mw_arp_test_preds.csv
artifacts/submissions/L18arp_mlp_mw__{raw_local,log1p_zindi}.csv
artifacts/submissions/E112_full7_arp__{raw_local,log1p_zindi}.csv
```

## What's next regardless of E112 result

After today's quota is done (4 remaining today, 10 tomorrow, 10 the day
after, comp closes May 3), the highest-leverage untested angles are:

1. **Extended temporal features** — if AR(p) lag-{1,2,3,12} won by 0.00035,
   try lag-{1..12, 24, 36} OLS, or piecewise linear trend slope, or
   exponential moving average residual. Each is "different temporal
   extrapolation that GBMs cannot construct from snapshot lags" — same
   thesis that worked for AR(p), just more dimensions.
2. **Per-month target decomposition** (Open Angle 1) — m1/m2/m3 submodels.
   Bigger structural change, bigger risk.
3. **Pseudo-labeling with E111** (Open Angle 5) — direct attack on the
   OOF→LB transfer issue.

Pick based on E112 outcome:
- E112 wins → temporal features (extend the winner)
- E112 ties/loses → per-month or pseudo-label (different angle)
