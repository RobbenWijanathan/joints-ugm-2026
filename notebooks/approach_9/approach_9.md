# Approach 9 — Time-Aware Mixture of Experts

## Motivation

Approach 0 remains the strongest submitted entry at **0.54384 public MASE**. The user reported roughly 0.7 for Approach 3. Approach 6's correction selected weight zero and reproduced Approach 0. Approach 9 tests distinct forecast structures and combines only their chronological out-of-fold (OOF) predictions. Public leaderboard scores did not determine any parameter, threshold, or blend weight.

## Why previous approaches were insufficient

| Approach | Model and target | Local validation | Public score | Main signal / limitation |
| --- | --- | --- | ---: | --- |
| 0 | HGB, tickets divided by pair opening scale | One late holdout: 0.909230 | 0.54384 | Pair opening and calendar; few movie-wide features |
| 3 | Global CatBoost, same normalized target | Three grouped folds: 0.814542 | About 0.7, team-reported | Movie/city and metadata; poorer public generalization |
| 6 | Approach 0 plus residual CatBoost | Three grouped folds: 0.765440; correction weight 0 | Not submitted | Final predictions equal Approach 0 |

Approaches 1, 2, and 4 contain only planned markdown placeholders. The previous local scores use different splits and should not be ranked directly against each other.

## Competition-aligned target

For every movie–cinema pair, `scale = max(mean(D1, D2, D3 tickets), 1)`. All experts predict or are converted to `target tickets / scale`. The official reconstructed-episode score is the mean row-wise `abs(actual - prediction) / scale`; lower is better.

## Episode construction

For each exact historical title, D1 is its earliest recorded date across cinemas. Pairs observed at least once on D1–D3 become cases. Absent daily transaction rows are zero-filled; D4–D10 sales become labels only. Titles without a complete D10 window are excluded. Standard and IMAX/3D variants share validation groups, while keeping each exact title's opening window. Test D1 comes from each title's earliest D4 target date minus three days; `test.csv` fixes the target pairs. No D4–D10 occupation or show counts enter features.

The test opening distribution is materially different: **91.1%** of target pairs have all three D1–D3 rows, versus **34.9%** of constructed historical pairs. The notebook reports ordinary OOF MASE and a separate **test-coverage-matched** diagnostic that weights historical 1/2/3-day opening cases to the observed test-history proportions. This weight uses no test labels and is not an official leaderboard score. Historical titles already running at the 1 April file boundary can have an approximate D1.

## Validation

Five expanding chronological folds start **15 May, 1 June, 15 June, 15 July, and 15 August 2025**. A fitting film's last target must precede its validation cutoff; all formats of an underlying film stay together. There are **25,571** OOF target rows. Every expert, the zero classifier, and Approach 0 are predicted on these identical later-film rows. Approach 0's original holdout was independently reproduced at **0.909230**, confirming case and feature parity.

## Expert A — Direct LightGBM

Seven separate LightGBM median/MAE regressors predict normalized D4–D10 demand. Features cover local D1–D3 ticket, occupancy and show behavior; movie/city opening totals and shares; known target calendar and ticket price; and conservative cinema, city, genre, and age categories. Three small OOF variants compared leaf size and whether only complete opening cases train the model. The selected variant uses all eligible pairs with 31 leaves. Tree count is selected using a purged earlier split inside each fitting fold, then refitted on the entire eligible fitting history.

## Expert B — Hierarchical movie/cinema forecast

Seven movie-level MAE LightGBM regressors predict normalized total target tickets for the eligible pair universe. The opening scale sums the eligible pairs' D1–D3 opening means. D3 share, a 0.2/0.3/0.5 three-day share, and a learned LightGBM share were compared OOF. Shares are clipped nonnegative and normalized to sum to one for each title and horizon. The selected method is the weighted three-day share. The pair universe follows `test.csv` at inference, so historical movie targets sum the analogous historical eligible pairs, including no later-entering cinema that lacks D1–D3 history.

## Expert C — Analog forecasting

Opening shape, occupancy, show pattern, movie size, local share, city, genre, age, and cinema describe each pair. Robust scaling and one-hot encoding are fitted only on earlier films. The nearest 5, 10, 20, or 30 historical pairs supply normalized seven-day target trajectories. Distance-weighted mean and median were compared OOF; **30-neighbor weighted median** won. Validation and test analogs never draw from future films.

## Approach 0 expert

The HGB configuration, 15 numeric inputs, normalization, clipping, and integer rounding reproduce Approach 0. Its predictions anchor every OOF comparison on identical rows and remain available as a blend component.

## Zero handling

Zero targets become more common at longer horizons and lower opening scales; the notebook saves the full horizon-by-scale table. A LightGBM binary classifier predicts whether the target is positive using known inputs. It acts only as a hard gate; its probability is never multiplied into an MAE forecast. OOF thresholds 0–0.6 were checked, and **0.5** passed the fold and overall criteria. It gates 48.4% of OOF rows and 40.7% of test rows.

## OOF blending

A 0.1-spaced convex grid enforces nonnegative weights summing to one. The global winner is **[Approach 0: 0, A: 0.8, B: 0, C: 0.2]**. Three broad opening-scale regimes improved four folds over the global blend and passed the ordinary-score guardrail, so the selected blend uses:

| Pair opening scale | Approach 0 | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| ≤50 | 0.3 | 0.7 | 0 | 0 |
| >50 to 200 | 0 | 1 | 0 | 0 |
| >200 | 0 | 0.3 | 0.3 | 0.4 |

Horizon-specific weights were also tested but did not beat the selected scale regime. OOF comparison favored rounding ticket counts before the zero gate. All weights, rounding, and the threshold were frozen before final test prediction.

## Ablations

| Variant | Ordinary OOF MASE ↓ | Test-coverage diagnostic ↓ | Change vs Approach 0 |
| --- | ---: | ---: | ---: |
| Approach 0 | 0.96861 | 0.57236 | — |
| Expert A | 0.97839 | 0.49697 | +0.00979 |
| Expert B | 1.03035 | 0.56706 | +0.06174 |
| Expert C | 0.97922 | 0.56821 | +0.01061 |
| A + B | 0.97930 | 0.49931 | +0.01070 |
| A + C | 0.96112 | 0.48759 | −0.00749 |
| A + B + C | 0.96209 | 0.49032 | −0.00651 |
| Approach 0 + A | 0.97120 | 0.49827 | +0.00260 |
| Approach 0 + A + B | 0.97241 | 0.50120 | +0.00380 |
| Approach 0 + A + B + C | 0.95620 | 0.49245 | −0.01241 |
| Best blend | 0.95166 | 0.47135 | −0.01695 |
| Best blend + zero gate | **0.91082** | **0.45423** | **−0.05778** |

Named subset blends require each named expert to have at least 0.1 weight. Their specific weights and fold mean/standard deviation are in `artifacts/ablation_results.csv`.

## Results

Approach 9 improves ordinary pooled local MASE by **5.97%** versus Approach 0 on the same five folds: **0.968605 → 0.910823**. Its test-coverage-matched diagnostic improves **0.572361 → 0.454234**. The latter may be more relevant to test-history completeness but remains an estimate. The final submission has **72,611** rows in sample ID order and differs from Approach 0 on **54,789** rows.

| Fold start | Approach 0 MASE | Approach 9 MASE | Approach 0 matched | Approach 9 matched |
| --- | ---: | ---: | ---: | ---: |
| 15 May | 1.57361 | 1.67190 | 0.78083 | 0.58952 |
| 1 June | 1.28659 | 0.76245 | 1.15802 | 0.68746 |
| 15 June | 0.66410 | 0.67190 | 0.43900 | 0.42897 |
| 15 July | 0.75153 | 0.71718 | 0.47056 | 0.40823 |
| 15 August | 0.91720 | 0.86606 | 0.52970 | 0.38686 |

The matched diagnostic improves in all five folds; ordinary MASE improves in three. Expert A's strongest split features include genre, cinema, city, D3 occupancy, opening ratios, and share trend. Expert B's strongest include movie opening slope and target weekday. Signed expert error correlations are **0.975–0.993**, so their diversity is limited despite distinct model structures.

## Stability across folds

Approach 0's ordinary fold mean/standard deviation are **1.03861 / 0.34209**; the final blend's are **0.93790 / 0.37260**. The first ordinary fold worsens and the second contributes a large share of the gain. The matched view is more consistent, but the reweighting makes early complete-case samples smaller. The selected weights were chosen and evaluated on these same five folds, so the reported improvement may be optimistic.

## Final selected ensemble

Selected A: all-pair 31-leaf direct LightGBM. Selected B: movie LightGBM plus weighted opening share. Selected C: 30-neighbor weighted median. Apply the scale-bucket weights above, round ticket counts, then set predictions to zero where `P(target > 0) < 0.5`. The final models and analog state are saved in `artifacts/`; every model file is below 200 MB. The verified [submission](artifacts/approach_9_submission.csv) uses `id,total_ticket` and nonnegative finite predictions.

## Limitations

The historical and test periods differ: training ends in September 2025, while test films extend into March 2026. Calendar and holiday effects therefore face seasonal shift. Historical D1 may be left-censored at the April data boundary. The test-coverage weighting corrects one visible distribution mismatch, not every difference. Hard zero gating may fail if actual test zero rates differ. Local OOF gains do not guarantee a public or private leaderboard gain or a top-ten rank.

## Next ideas

Check a later complete-opening holdout and monitor the private leaderboard after an authorized submission. If the gate behaves poorly, retest its threshold or disable it using new private evidence only after the competition allows it; avoid tuning repeatedly on the public leaderboard.

## Reproduce and artifacts

Install `requirements.txt` in a Python 3.14 environment and run `approach_9.ipynb` top to bottom from anywhere within the repository. `approach_9.py` contains the same executable code. Required artifacts include OOF/test predictions, expert and ablation scores, ensemble/zero-gate searches, fold/horizon/scale diagnostics, two fold/horizon charts, feature importance, analog diagnostics, saved models, and `run_summary.json`. The organizer CSVs are read without modification.
