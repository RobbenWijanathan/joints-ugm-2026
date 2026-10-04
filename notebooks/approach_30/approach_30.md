# Approach 30 — M5 1st-Place DRFAM Adaptation

## Original M5 winner

The [official M5 winner package](https://github.com/Mcompetitions/M5-methods/tree/master/Code%20of%20Winning%20Methods/A1) contains six forecast families. Three recursive families fit a model by store, store × category, and store × department. Their prediction code forecasts one day, writes that forecast into the future sales series, recomputes dynamic lag and rolling features, and continues to the next day. Three nonrecursive families fit the same three groupings and predict future rows from prepared features without feeding earlier forecasts back. The [final ensemble code](https://github.com/Mcompetitions/M5-methods/blob/master/Code%20of%20Winning%20Methods/A1/3.%20code/3.%20predict/3-1.%20Final%20ensemble.py) aligns the six outputs by ID and averages them equally.

The [recursive store training code](https://github.com/Mcompetitions/M5-methods/blob/master/Code%20of%20Winning%20Methods/A1/3.%20code/2.%20train/1-1.%20recursive_store_TRAIN.py) uses LightGBM GBDT with Tweedie power 1.1, subsample 0.5, feature fraction 0.5, learning rate 0.015, max bin 100, and `boost_from_average=False`. It reads prepared sales, price, calendar, lag, and mean-encoding tables. The [nonrecursive code](https://github.com/Mcompetitions/M5-methods/blob/master/Code%20of%20Winning%20Methods/A1/3.%20code/2.%20train/2-1.%20nonrecursive_store_TRAIN.py) fits separate models to prepared features. These long M5 lags and large tree settings reflect years of retail history and are not appropriate for three observed movie days.

**Copied principles:** three nested grouping levels; separate direct and genuinely recursive forecasting; equal average of six forecasts before adapted ensembles; recent lags, group history, price, and calendar features.

**Adapted principles:** movie × cinema series, D1–D3 context, seven forecast days, past-only launch priors, support-based fallback, small LightGBM models, and official scaled absolute-error evaluation.

## Mapping M5 hierarchy to movie-ticket data

The bottom series is movie × cinema. A five-fold chronological pilot favored city over cinema as the pooling root (folds 1–4 weighted MASE **0.94527 vs 0.94960**). The chosen mapping is M5 store → **city**; store × category → **city × broad genre family**; store × department → **city × broad genre family × age rating**. The six broad families are Suspense, Drama, Family, Comedy, Action, and Other, assigned from the first listed genre. This nested mapping is a practical adaptation, not a claim that a city literally corresponds to an M5 store.

The support audit found 67/359/899 historical city pools at levels 1/2/3, with median 44/7/2 films and 336/63/21 target rows. Equivalent cinema counts were 117/614/1501, with median 41/6/2 films. The minimum was one film at both finer levels. [Pool support](artifacts/pool_support.csv) includes every observed group, historical support, test rows, and ten-film fallback status. [Fallback audit](artifacts/fallback_audit.csv) shows validation coverage under thresholds 5, 10, and 20. The implemented minimum prior-film counts are 10/5/5 at levels 1/2/3.

## Episode construction

Use the competition-aligned exact-title episodes from Approaches 15 and 27: historical D1 is the first recorded date of an exact title across cinemas; test D1 is the first D4 date minus three days. Missing transaction days become zero. Film format variants remain separate episodes but share a validation film group. Approach 27 used this definition and achieved the strongest documented public score, **0.50565**. The earlier canonical-date audit is retained as a sensitivity check, not silently substituted.

## Features

Shared inputs are D1–D3 ticket, show, and occupancy levels and trends; two- and three-day means, spread, ratios and recent weighted mean; movie/city opening totals and shares; known future weekday, holiday and horizon; metadata; and city ticket-price levels. The three price categories are static per city, so no price momentum is fabricated. Calendar variants were compared on folds 1–2; the full known holiday/day categories performed better overall. Month and day of month remain excluded because prior experiments found temporal shift.

## Historical encodings

Global, city, city × genre, city × genre × rating, primary-genre, and opening-scale demand means and support counts are computed from films whose **entire D1–D10 episode ended before the target film's D1**. Each mean is shrunk toward its parent with 30 pseudo-observations. Validation priors are recomputed from that fold's fitting films; the test receives only completed training films. [The encoding audit](artifacts/historical_encodings_audit.csv) records the latest allowed source date for every historical film.

## Direct forecasting

Seven horizon-specific LightGBM regressors are fitted per pooling level. D5–D10 direct inputs retain the observed D1–D3 opening features; they never use predicted D4–D9 tickets. A level uses a categorical fallback route and its matching past-only hierarchy prior.

## Recursive forecasting

One step-ahead LightGBM regressor per level learns from actual past three-day windows within fully completed training episodes. Validation and test inference start from actual D1–D3, predict D4, replace the oldest lag with predicted D4, recompute lag/rolling features, and repeat through D10. Actual future shows, occupancy, and tickets never enter rollout inputs. Later-horizon accumulation is visible at D10: recursive mean MASE **0.93715**, direct mean **0.75346**. Recursion helps on D4–D6 and D8, but hurts on D7, D9, and especially D10.

## Partial pooling

One categorical routed model is trained per level/family/horizon/fold. Routes are global → city → city × genre → city × genre × rating, subject to past-film support; sparse routes fall back upward. This is deliberate partial pooling, rather than thousands of tiny dedicated models. **40 OOF models per level** were fitted (seven direct plus one recursive in each of five folds), then **8 final models per level**. The additional objective/calendar/hierarchy/global audits fit comparison models. Fine grouping did not improve the final MASE consistently.

## LightGBM objectives

The original M5 Tweedie power 1.1 was compared with normalized-target L1 on the same two early chronological folds. Weighted MASE was **1.49364 Tweedie vs 1.50877 L1** for direct, but **1.61085 Tweedie vs 1.56677 L1** for recursive. Across both families, L1 won **1.53777 vs 1.55225** and was used for the six experts. An earlier inner chronological split selected 88 L1 and 55 Tweedie trees. Both used M5-inspired subsample 0.5, feature fraction 0.5, and max bin 100 with smaller trees suited to this dataset.

## Validation

The established five expanding, film-grouped chronological folds evaluate the same 25,571 target rows and official row-scaled absolute error as A27. A fitting film's D10 must precede the fold cutoff. Fold 5 was inspected by earlier approaches and is a diagnostic, not fresh confirmation. [Scores](artifacts/expert_scores.csv), [folds](artifacts/validation_by_fold.csv), [horizons](artifacts/validation_by_horizon.csv), [opening scales](artifacts/validation_by_scale.csv), and [opening-history coverage](artifacts/validation_by_history.csv) are saved.

## Six-expert ensemble

`R1,R2,R3` and `D1,D2,D3` each predict every row. The faithful M5 candidate is their exact equal mean, with no fitted weights. Its OOF MASE is **1.009054**. Six-expert median is **1.003509**. A prespecified small nonnegative simplex grid found a level-1 pair with better selection-fold MASE, but it failed the multi-fold improvement gate; the equal mean was retained as the official six-expert blend. [OOF predictions](artifacts/oof_six_experts.csv), [test predictions](artifacts/test_six_experts.csv), and [ensemble search](artifacts/ensemble_search.csv) are saved.

## Ablations

| Candidate | Ordinary OOF MASE | Complete D1–D3 | Latest fold |
| --- | ---: | ---: | ---: |
| A27 champion | **0.892157** | **0.388154** | **0.864364** |
| Global LightGBM | 0.967446 | 0.494752 | 1.019299 |
| Mean direct | 1.016563 | 0.538887 | 0.988494 |
| Mean recursive | 1.023644 | 0.476485 | 0.990975 |
| Six-expert equal mean | 1.009054 | 0.490729 | 0.984652 |
| Six-expert median | 1.003509 | 0.487179 | 0.981636 |

Individual direct/recursive level scores are below; the complete table includes fold mean, spread, worst fold and champion correlation in [expert scores](artifacts/expert_scores.csv). [Objective](artifacts/objective_ablation.csv), [calendar](artifacts/calendar_ablation.csv), [direct versus recursive](artifacts/direct_vs_recursive.csv), and [pooling](artifacts/pooling_analysis.csv) audits are also saved.

## Error diversity

Signed normalized-error correlations among the six experts range **0.9922–0.9993** (mean **0.9953**); their correlations with A27 are **0.9876–0.9903**. This is little independent error signal. Even a 5% zero-preserving A27 + M5 blend worsened selection-fold MASE to **0.90020** and complete-history MASE to **0.38997**; no champion blend passed the preset gate. See [correlation matrix](artifacts/expert_correlations.csv) and [champion blend search](artifacts/champion_blend_search.csv).

## Results

| Expert | Ordinary OOF MASE |
| --- | ---: |
| R1 / R2 / R3 | 1.024937 / 1.027267 / 1.026219 |
| D1 / D2 / D3 | 1.012255 / 1.021575 / 1.021106 |
| Equal six | 1.009054 |
| A27 champion | **0.892157** |

The original three structural ideas were implemented, but this architecture did **not** transfer well to the movie launch problem. The global reference beats all six specialized experts. The user reported a **0.50920 public score** for `submission_A.csv`, versus **0.50565** for A27; A30 is worse by **0.00355**. A27 remains the strongest documented public submission. End-to-end runtime was **63.3 seconds** in the available local environment; process peak memory was unavailable.

## Submission candidates

Only [submission_A.csv](artifacts/submission_A.csv) was generated: the faithful six-expert mean in sample order. It was submitted and scored **0.50920 public** (user-reported). The selected weighted six-expert candidate equals this mean, so a duplicate B file was omitted. No A27 + M5 blend passed the validation gate, so C and D were omitted. **Recommendation: keep A27; no second A30 submission is supported.** [Saved models](artifacts/models.joblib) and [run summary](artifacts/run_summary.json) support reproduction. The run summary records model selection before the public score was known.

## Differences from original M5

M5 fitted local models to ten stores, three categories, and seven departments from years of retail history, with long lags and 28 forecast days. Here a categorical routed model shares strength across sparse city/genre/rating pools, uses only three observed launch days, rolls seven days, and minimizes competition MASE after comparing Tweedie with L1. The original equal mean remains unchanged for the faithful candidate.

## Limitations

The first recorded title date may be an imperfect true release date for films already active before April 2025. The test has far more complete D1–D3 histories than historical validation; results by history coverage are reported separately. Recursive training uses observed historical lags, while inference uses its own forecasts, creating a distribution mismatch. Fine-group fallback remains common in early folds despite broad genre families. The Kaggle writeup page was unavailable during this run; the original-method description above was verified against the official winning-code repository.
