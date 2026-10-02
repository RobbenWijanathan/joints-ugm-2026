# Approach 6 — Residual Correction of Approach 0

## Motivation

Approach 0 beat Approach 3 on the public leaderboard (approximately 0.5 versus 0.7 MASE, as reported by the team). This experiment keeps Approach 0 as the primary predictor and tests whether extra context explains its remaining errors. Public scores were not used to choose features, parameters, or alpha.

## Base model

The notebook reproduces Approach 0's exact-title D1 rule, pairs observed on D1–D3, zero-filled missing transaction dates, seven D4–D10 targets, and `scale = max(mean(D1:D3 tickets), 1)`. It uses Approach 0's 15 features and unchanged `HistGradientBoostingRegressor(loss='absolute_error')` configuration. Predictions are multiplied by scale, clipped at zero, and rounded to ticket counts. Its original one-holdout score reproduces **0.909230** (5,390 rows).

## OOF residual construction

Seven expanding inner windows from 1 May to 14 August 2025 generate 20,783 historical predictions from base models that never fitted the predicted film. The normalized residual is `actual / scale - base_normalized_prediction`. The residual model for each outer fold uses only inner OOF films whose **last D4–D10 label precedes** that fold's start. Standard, IMAX, and 3D variants share a fold.

## Residual features

- **B, static context:** base normalized/ticket predictions, horizon, scale, cinema, city, genre, age rating, target weekday/day type, holiday type/name, and supplied ticket price.
- **C, opening context:** B plus movie-wide tickets, shows, occupancy, trend and ratios; movie-city tickets and trend; and cinema/city shares. Every aggregate uses only the exact title's D1–D3 rows.

The residual CatBoost has MAE loss, depth 4, 350 fixed iterations, learning rate 0.035, L2 regularization 20, and seed 2026. Fixed iterations avoid using outer-fold outcomes for early stopping. Titles, original titles, directors, writers, producers, and casts are excluded.

## Leakage prevention

Historical D1–D3 construction is unchanged from Approach 0. No D4–D10 occupation or show values enter either model. The three outer validation windows begin 15 June, 15 July, and 15 August; a base fitting film must have **all** targets before the cutoff. Residual fitting data consists solely of earlier inner OOF predictions. Aggregates are made per title from its opening history, with no future-movie totals or target labels. The only compatibility changes are reading cinema IDs as strings, attaching static/context columns, and grouping title formats for validation.

## Validation

The official row-wise MASE is `mean(abs(actual - rounded_nonnegative_prediction) / scale)`. The three outer windows contain 18,116 forecast rows. Their scores are directly comparable within this experiment; Approach 0's published 0.909230 used a different single holdout.

## Alpha shrinkage

For both feature sets, the notebook scores `base_normalized + alpha × predicted_residual` at alpha `0, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00`. Selection uses only outer OOF outcomes and requires lower pooled MASE plus improvement in at least two folds. No positive alpha met that rule, so **alpha = 0**. Horizon-specific alpha was not used because the global correction did not show stable benefit.

| Alpha | B MASE | C MASE |
| ---: | ---: | ---: |
| 0 | 0.765440 | 0.765440 |
| 0.10 | 0.767125 | 0.767390 |
| 0.20 | 0.770169 | 0.770883 |
| 0.30 | 0.774733 | 0.775890 |
| 0.50 | 0.787139 | 0.786657 |
| 0.75 | 0.808134 | 0.805453 |
| 1.00 | 0.833691 | 0.826638 |

## Ablations and results

| Variant | Pooled MASE | Fold 1 | Fold 2 | Fold 3 | Change vs base |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: Approach 0 base | **0.765440** | 0.664099 | 0.751529 | 0.917203 | — |
| B: static residual, alpha 1 | 0.833691 | 0.771145 | 0.875698 | 0.872536 | +0.068250 |
| C: opening residual, alpha 1 | 0.826638 | 0.744660 | 0.830092 | 0.933468 | +0.061198 |
| D: selected B, alpha 0 | **0.765440** | 0.664099 | 0.751529 | 0.917203 | 0 |

Lower is better. Movie/city context reduced the *raw* residual model's pooled error relative to B, but both corrected models worsened the base, and C's fold effects were inconsistent. It did **not** establish useful incremental signal for the final submission. The unused B corrector's largest model-usage features are genre, base normalized prediction, scale, day type, and age rating; importance is not evidence of benefit or causation. Detailed fold, horizon, scale-bucket, and alpha scores are saved in `artifacts/`.

## Comparison with Approach 0

Approach 6 does **not** beat Approach 0 locally. Its selected alpha is zero, so the submitted predictions are those of a newly fitted Approach 0 base model. The pooled 0.765440 is from three grouped chronological folds and must not be compared numerically with Approach 0's 0.909230 single-holdout score as if they were the same validation set.
The resulting 72,611 ticket predictions were also checked to match the repository's existing Approach 0 submission exactly.

## Limitations

Historical D1 is approximated by the first transaction date in the available training file; some films may already be running at the dataset boundary. The residual target pool starts in May, leaving fewer earlier films for the first outer fold. The alpha/feature choice is based on the same three OOF folds used to report it, so even a gain would need later confirmation. Public and private leaderboards may differ from these local windows.

## Next experiment

Before revisiting a correction, inspect fold-3 errors and test a separate, predeclared later validation window. Keep the Approach 0 base as the default until a correction improves multiple later folds.

## Run and artifacts

From the repository root, install `notebooks/approach_6/requirements.txt` in a Python 3.14 environment, then run `approach_6.ipynb` top to bottom. The equivalent `approach_6.py` can be run from the repository root. Both write only to this folder's `artifacts/`, including inner/outer OOF predictions, alpha and ablation tables, horizon and scale diagnostics, feature importance, two saved models, `run_summary.json`, a test audit, and the verified [submission](artifacts/approach_6_submission.csv). The submission has the exact sample ID order and 72,611 nonnegative integer predictions.
