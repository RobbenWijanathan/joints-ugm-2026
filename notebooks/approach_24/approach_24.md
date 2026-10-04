# Approach 24 — Structural cinema operations forecasting

## Reproduce

From the repository root, install `notebooks/approach_24/requirements.txt`, then run:

```powershell
python notebooks/approach_24/approach_24.py
```

`approach_24.ipynb` contains the same executable pipeline. Seed: **2026**. All writes stay inside this folder. It reads the supplied dataset and frozen Approach 15 episode builder, OOF benchmark and public-champion submission. The exact Approach 15 source hash is checked before building features.

## Method

For each movie–cinema pair, infer seats per show from observed D1–D3 tickets, shows and occupancy. A sparse or inconsistent opening estimate is shrunk toward that cinema's median from **earlier completed films**, then the city's median, then a fixed 150-seat fallback. The estimate is clipped to 30–450 seats per show; this bounds rounding and near-zero occupancy artifacts. Historical target-day operations never enter the capacity or model features.

Seven horizon-specific LightGBM model triples forecast:

1. The probability of any show (`P(active)`).
2. Show count conditional on an active day.
3. Occupancy rate conditional on an active day.

Primary ticket reconstruction is `capacity × P(active) × shows_if_active × occupancy_if_active / 100`. Hard active gating at `P(active) >= 0.5` and the unshrunk opening capacity are explicit ablations. The frozen movie-total/share expert from Approach 15 is evaluated as a comparator. Small blends with A15-B preserve its zeros in the primary candidates.

The official local metric is `mean(abs(actual - prediction) / max(mean(D1:D3 tickets), 1))`. Operation forecasts are also evaluated directly against D3 persistence. Five historical validation folds group film formats and fit only films with completed D10 targets before each cutoff. Folds 1–4 rank candidates. The latest fold has been inspected in earlier work and is a diagnostic, not an untouched holdout. This validation may still differ substantially from Kaggle's hidden test distribution.

No AutoML, external training data, future operation feature, or public-score tuning is used. The maximum pack is three distinct, sample-ordered submission CSVs; **zero submissions is an acceptable outcome if the preset improvement gates fail**. The full output, ablations and decision are in [artifacts/results.md](artifacts/results.md).

## Result

The three operation components beat their simple D3/earlier-film baselines overall. The resulting ticket forecast scored **1.113582** ordinary OOF MASE versus **0.898637** for A15-B. It improved positive-sale days but substantially overpredicted zero-sale days (45.8% of validation). Hard activity gating, capacity variants, frozen A15-B zeros and 10–50% blends did not clear the preset ticket gates. **No Approach 24 submission was produced.** Keep A15-B as the public champion.
