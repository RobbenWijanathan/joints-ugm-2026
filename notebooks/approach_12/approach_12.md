# Approach 12 — Chronological distribution-shift study

## Result and recommendation

Approach 9 scored **0.51756 public MASE**, versus Approach 0's **0.54384**. The test set has complete D1–D3 history for **91.14%** of pairs, versus **34.86%** in the reconstructed historical set. Test targets run from October 2025 through March 2026; historical labels end in September 2025. These shifts, plus selection on the same five local folds, plausibly explain why Approach 9's coverage-matched local estimate (**0.45423**) was optimistic. Hidden test labels are unavailable, so the gap cannot be attributed precisely. The Approach 9 experts' signed errors were highly correlated.

**Test `submission_B.csv` first.** Its 40% Approach 9 / 30% prior model / 30% structural forecast blend improves the coverage-matched score in **all five** chronological folds. It has ordinary OOF MASE **0.90153**, coverage-matched MASE **0.43198**, and complete-history MASE **0.36143**. `submission_A.csv` has the best matched average (**0.42900**) and complete-history score (**0.35577**) but improves four of five matched folds. These are local diagnostics, not expected leaderboard scores.

## Validation and leakage controls

Use the same 25,571 rows and five purged, expanding chronological folds as Approach 9. A fitting film's last D10 target must precede the validation film's D1. Format variants share a film group. MASE is row-wise absolute ticket error divided by `max(mean(D1:D3 tickets), 1)`. The coverage-matched score reweights historical 1/2/3-day openings to the observed test-history coverage and is **not** the official leaderboard score.

Future `total_show` and `occupation_rate` are labels for auxiliary models. Ticket models see only predictions: four chronological inner blocks produce strictly past-trained predictions, with a deterministic D3 fallback for the earliest 20% of films. Outer validation and test receive predictions from models trained only on earlier fitting films. Historical cinema/city/genre/scale priors use only films whose D10 precedes the query film's D1; validation priors are frozen at each fold cutoff. Capacity features come only from observed D1–D3, with clipping bounds learned on fitting rows. True D4–D10 shows or occupancy never enter a ticket-model feature.

## Cheap Approach 9 variants

| Variant | Ordinary OOF | Complete D1–D3 | Coverage matched | Test zeros |
| --- | ---: | ---: | ---: | ---: |
| Gate 0.50 | 0.91082 | 0.38793 | 0.45423 | 40.73% |
| Gate 0.45 | 0.91334 | 0.38875 | 0.45446 | 37.62% |
| Gate 0.40 | 0.91855 | 0.39321 | 0.45840 | 34.45% |
| Gate 0.35 | 0.92754 | 0.39698 | 0.46300 | 31.20% |
| No gate | 0.95166 | 0.40280 | 0.47135 | 9.16% |
| 90% A9 + 10% A0 | 0.91014 | 0.39411 | 0.45902 | 29.09% |
| 80% A9 + 20% A0 | 0.91059 | 0.40161 | 0.46511 | 26.97% |
| 70% A9 + 30% A0 | 0.91247 | 0.41090 | 0.47292 | 26.34% |

Full-precision scores, fold statistics, zero rates, horizon and opening-scale slices are in `artifacts/cheap_variants.csv` and `artifacts/cheap_slices.csv`. The 0.50 gate remains best on these local rows; 0.40 is a lower-zero-rate hedge.

## New-model ablations

All rows below use the same chronological OOF targets. `Core` contains D1–D3 trajectory, movie/city trajectory, known calendar and price, and conservative categorical features. `Prior` adds smoothed medians and counts from earlier films. The specialist routes complete D1–D3 cases to a model trained only on complete cases; partial cases use the all-case model.

| Candidate | Ordinary OOF | Complete D1–D3 | Coverage matched |
| --- | ---: | ---: | ---: |
| Approach 9 submitted | 0.91082 | 0.38793 | 0.45423 |
| Approach 0 | 0.96861 | 0.52129 | 0.57236 |
| Core | 0.96163 | 0.40925 | 0.47905 |
| Core + capacity | 0.94400 | 0.39349 | 0.46296 |
| Core + priors | 0.95025 | 0.38159 | 0.45549 |
| Core + capacity + priors | 0.94921 | 0.38956 | 0.46209 |
| Complete specialist, no intermediates | 0.96909 | 0.47322 | 0.53380 |
| Specialist + predicted shows | 0.97418 | 0.47793 | 0.53749 |
| Specialist + predicted occupancy | 0.97118 | 0.46995 | 0.53107 |
| Specialist + both | 0.96832 | 0.47361 | 0.53365 |
| Specialist + both + structural feature | 0.96327 | 0.45937 | 0.52096 |
| Full calendar | 1.00121 | 0.48964 | 0.55334 |
| No raw month | 0.97849 | 0.48717 | 0.54744 |
| Generic calendar | 0.96832 | 0.47361 | 0.53365 |
| Cyclical month | 0.99329 | 0.48233 | 0.54689 |
| Horizon-specific LightGBM L1 | 0.98101 | 0.43781 | 0.50779 |
| Horizon-specific HGB absolute error | 0.99491 | 0.44229 | 0.51411 |
| Structural forecast alone | 0.92842 | 0.37447 | 0.44775 |

The specialist and intermediate features did not improve the final ticket regressor. The strictly earlier-film priors improve the core model's complete-history score. The structural forecast works better as a separate prediction blended with other models than as a feature in the specialist. Exact full-precision ablation scores, fold mean/median/worst/standard deviation, zero rates, and all five folds are in `artifacts/model_ablation.csv`; horizon and scale slices are in `artifacts/model_slices.csv`.

## Auxiliary model quality

On the 25,571 outer-fold rows, predicted future shows have MAE **3.2960** versus **4.0365** for carrying D3 shows forward. Predicted occupancy has MAE **10.4856 percentage points** versus **13.8224** for carrying D3 occupancy forward. Per-fold values and row-level strict OOF predictions are in `artifacts/intermediate_quality.csv` and `artifacts/intermediate_oof.csv`.

## Final submissions

| File | Formula | Ordinary OOF | Complete D1–D3 | Coverage matched | Test zeros |
| --- | --- | ---: | ---: | ---: | ---: |
| `submission_A.csv` | 50% prior model + 50% structural forecast, gate 0.50 | 0.90553 | 0.35577 | **0.42900** | 40.69% |
| `submission_B.csv` | 40% A9 + 30% prior model + 30% structural forecast, gate 0.50 | **0.90153** | 0.36143 | 0.43198 | 40.68% |
| `submission_C.csv` | Formula A with gate 0.40 | 0.91026 | 0.36101 | 0.43293 | 34.39% |

| Candidate | Fold mean | Fold median | Worst fold | Fold SD | Matched folds better than A9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Approach 9 | 0.93790 | 0.76245 | 1.67190 | 0.37260 | — |
| A | 0.92402 | 0.72978 | 1.71489 | 0.40085 | 4/5 |
| B | 0.92421 | 0.71900 | 1.69379 | 0.38993 | 5/5 |
| C | 0.93416 | 0.73126 | 1.70176 | 0.38925 | 3/5 |

The ordinary worst fold is slightly worse for every new submission than for Approach 9, while B improves the coverage-matched score in all five folds and across all seven horizons. That supports B as the most stable first test for the much more complete test-history mix.

OOF blend scores use continuous ticket estimates. Submission files round to whole tickets; replaying that rounding on OOF changes the reported ordinary and matched scores by less than 0.00003.

The prior model alone with gate 0.50 scores 0.43999 matched; structural alone with gate 0.50 scores 0.43910. The simple convex pure-new grid selects 50/50. The constrained blend grid requires at least 20% A9, 20% prior model, and 20% structural; among candidates improving all five matched folds and ordinary OOF, it selects 40/30/30. Approach 0 receives zero weight. All blend weights and gate thresholds use OOF labels only. `artifacts/pure_new_blend_grid.csv`, `artifacts/blend_grid.csv`, `artifacts/new_gate_variants.csv`, `artifacts/final_selection.csv`, `artifacts/final_folds.csv`, and `artifacts/final_slices.csv` contain the exact diagnostics.

The signed normalized-error correlations with Approach 9 are **0.9977** for the gated prior model and **0.9946** for the gated structural forecast. The gains are modest and the errors remain highly correlated. The structural forecast still improves the matched score on its own and adds enough complementary information to help the blend. Complete pair history, rather than public leaderboard feedback, drives the selection. The local-to-public gap may persist or widen.

## Reproduce

From the repository root, create a Python 3.14 environment, install `notebooks/approach_12/requirements.txt`, and run `python notebooks/approach_12/approach_12.py` or the equivalent `approach_12.ipynb` top to bottom. The script reads the original `dataset/*.csv` and immutable Approach 9 OOF/test prediction artifacts. It writes models, diagnostics, and only three submission CSVs under `notebooks/approach_12/artifacts/`. Every submission has exactly the sample IDs and order, 72,611 rows, finite nonnegative integer ticket predictions, and no missing values. Existing approach folders remain untouched.
