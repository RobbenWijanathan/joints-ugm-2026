# Approach 33 — Recruit Restaurant Winner Adaptation

## Original Recruit competition

[Recruit Restaurant Visitor Forecasting](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting) asked for future restaurant visitors by venue and date, scored by RMSLE. Its first-place [writeup](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting/writeups/pppp-solution-public-0-471-private-0-505) and [public LightGBM notebook](https://www.kaggle.com/code/pureheart/1st-place-lgb-model-public-0-470-private-0-502) were referenced for this experiment, but their full content was not accessible here. The 255-leaf, depth-9, 0.007-learning-rate setting in this experiment comes from the supplied brief and is treated as *Recruit-inspired*, not verified as the winner's exact model.

## Source-supported winning ideas

The [competition page](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting) confirms venue/date forecasting and RMSLE. [Shize Su's own Recruit writeup](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting/writeups/shize-su-my-7-day-journey-in-this-competition-and-) explicitly describes **39 separate future-day feature sets and models**, removing target and reservation data that would not yet exist for each day. That was a 48th-place solution, so the seven-model design is source-supported as a Recruit competitor's idea, **not established here as the first-place team's exact architecture**. [Shize's holiday reproduction](https://www.kaggle.com/competitions/recruit-restaurant-visitor-forecasting/discussion/49272) reports a first-place-style LightGBM implementation improving after a conservative holiday correction. This motivates a local calendar audit, not a copied adjustment.

## Mapping restaurant demand to movie-ticket demand

Restaurant → cinema; visitors → `total_ticket`; restaurant visit history → past completed movie launches at the cinema; restaurant genre/area → movie genre/city; reservations → known D1–D3 shows and occupancy; 39 future dates → D4–D10. These are **our adaptations**. Unlike recurring restaurant demand, a movie launch has only three observed dates and a short decay curve.

## Horizon-specific datasets

The script constructs `dataset_D4` through `dataset_D10` as seven separate in-memory training and forecast matrices. Each uses target-date calendar information and a horizon-specific last-observed ticket/show/occupancy lag, with no D4–D10 actuals in features. See [feature manifest](artifacts/horizon_feature_manifest.csv). A pooled one-model reference uses the same feature families plus horizon to test whether separation itself helps.

## Opening features

D1–D3 tickets, shows, and occupancy supply levels, trends, ratios, spread, recent weighting, per-show tickets, and movie-wide opening totals and cinema shares. Implied capacity is computed only when both shows and occupancy are usable; each fit clips that feature to its own training 99.5th percentile. A missing historical transaction day is zero-filled under the established A15 episode definition.

## Historical cinema/city priors

Horizon-specific mean, median, spread, support, and last 3/5/10/20 completed-film means are calculated for cinema, city, genre, combinations, weekday, rest day, and holiday. A source film's D10 must be **strictly before** the current film's D1; fold validation priors are recomputed from fitting films only. Sparse means shrink toward city or global values. [Prior audit](artifacts/historical_priors_audit.csv) records the latest allowable source date.

## Calendar and holiday engineering

The supplied calendar provides weekdays, holidays, rest-day blocks, day before/after holiday, and distance to holidays. The limited calendar omits external school-event knowledge. A minimal-to-full incremental ablation tests distance and date/name features; no named-event correction is assumed. `ticket_prices.csv` contains **ceilings by city and day category**, not observed ticket prices.

## LightGBM

The reference uses the supplied Recruit-inspired raw-ticket L2 configuration (255 leaves, depth 9, min leaf 50, rate 0.007, feature fraction 0.6, bagging 0.8). Metric-aware alternatives use normalized-ticket L1 and log-ticket L2, evaluated on official MASE. Three manually specified tree configurations use an inner chronological stop, followed by two earlier folds for objective/parameter/feature choices. No AutoML is used. Seven saved final models are in `artifacts/model_D4.joblib` through `model_D10.joblib`. XGBoost was omitted because the core seven-vs-pooled and objective tests already require many fits, and the existing alternatives provide little independent error signal.

## Validation

Five expanding, chronological film-grouped folds match A15/A27. All format variants remain together. A fitting film's full target window precedes the validation start. Official MASE is mean absolute ticket error divided row-wise by `max(mean(D1:D3 tickets),1)`. The test has 91.1% complete D1–D3 histories versus 34.9% in historical reconstruction, so complete-history and test-domain-weighted results are reported alongside ordinary MASE. Fold 5 was examined in earlier approaches and is a diagnostic, not an untouched holdout.

## Ablations

[Objective](artifacts/objective_ablation.csv), [manual parameter search](artifacts/parameter_search.csv), [inner stopping](artifacts/inner_early_stopping.csv), [feature families](artifacts/feature_ablation.csv), [complete-history weighting](artifacts/complete_weighting.csv), [event calibration](artifacts/event_calibration.csv), and [champion blends](artifacts/blend_search.csv) preserve the measured comparisons. Feature additions are sequential, so their deltas are conditional on earlier families. Feature ablations and choices use folds 1–2 only; the final comparison uses all five.

## Results

| Candidate | Five-fold ordinary MASE | Notes |
| --- | ---: | --- |
| Recruit-inspired raw-ticket L2 | 2.511304 | 255 leaves / depth 9 / rate 0.007; raw L2 poorly matches scaled error. |
| Normalized-ticket L1, seven models | 0.972307 | Same selected base features; no complete-history weighting. |
| Log-ticket L2, one pooled model | 0.961201 | Same families and validation rows. |
| Log-ticket L2, seven horizon models | 0.957148 | Wins against pooled in 3/5 folds, a small 0.004053 gain. |
| Frozen A27 champion | 0.892157 | Public score 0.50565. |
| **A27 90% + A33 10%, preserve A27 zeros** | **0.889486** | Weight chosen on folds 1–4; fold 5 checked afterward. |

Seven-model D4–D10 MASE: **0.760298, 0.876180, 1.175922, 1.172284, 1.014040, 0.987764, 0.713546**. Across folds, the seven-model score is **1.741146, 0.849597, 0.751267, 0.734759, 0.856781** (unweighted fold mean **0.986710**, population standard deviation **0.380465**, worst **1.741146**). It does not beat A27 standalone in any fold. [Fold](artifacts/validation_by_fold.csv), [horizon](artifacts/validation_by_horizon.csv), [opening scale](artifacts/validation_by_scale.csv), [calendar](artifacts/validation_by_calendar.csv), [genre](artifacts/validation_by_genre.csv), [cinema history](artifacts/validation_by_cinema_history.csv), [opening-history coverage](artifacts/validation_by_complete.csv), [occupancy](artifacts/validation_by_occupancy.csv), and [shows](artifacts/validation_by_shows.csv) audits provide segment scores.

The two early feature-selection folds favor **opening-only** features at **1.395409 MASE**. Adding cinema priors worsens to **1.416309**; adding city/genre priors worsens to **1.465322**. Deep completed-film means recover to **1.428748**, and movie-wide context to **1.400341**, but neither beats opening-only. Calendar, holiday-distance, price, and metadata expansions end at **1.421236** with full calendar. Thus deep history has the largest favorable *conditional* step (−0.036574), while no added family earns inclusion in the selected model. Known holiday-distance features shift **1.406488 → 1.407706**, so they add no pilot gain. A 0.9 multiplier for three-day rest blocks improves folds 1–4 **0.983252 → 0.981028** but worsens fold 5 **0.856781 → 0.857243**; no event-adjusted submission is promoted.

Complete-history weighting was rejected on folds 1–2: it worsened ordinary MASE on both and complete-history MASE materially on fold 2. The selected seven-model complete-history MASE is **0.402366**, versus A27's **0.388154**. The large mismatch between historical and test opening coverage therefore remains a risk.

## Champion comparison

A27's documented public score is **0.50565**; A30 scored **0.50920** and A33-C scored **0.50732** (user-reported). A27 remains the public champion. The script merges its frozen OOF on `row_id` and compares exact same validation rows, including signed normalized-error correlation and 5–50% normal/zero-preserving blends. Public scores were not used to select any A33 setting.

Signed normalized-error correlation between A27 and the seven-model forecast is **0.988065**, so the methods are highly similar. The chosen 10% zero-preserving blend improves **4/5 folds** (fold 1 worsens), ordinary MASE **0.892157 → 0.889486**, complete-history **0.388154 → 0.380690**, test-domain-weighted **0.482447 → 0.477862**, and latest fold **0.864364 → 0.857496**. On folds 1–4 alone the gain is smaller: **0.899385 → 0.897806**. That local gain did not transfer to the public leaderboard: A33-C scored **0.50732**, **0.00167** worse than A27. The private score is unknown.

## Submission candidates

The script can write A (Recruit-inspired raw L2), B (selected seven-model alternative), C (champion blend only if it improves ordinary, complete, domain-weighted, latest-fold, and at least three folds), and D (event-calibrated alternative only if earlier-fold selection and latest-fold check both improve). All outputs use sample order and are validated for count, ID uniqueness, finite nonnegative predictions. Diagnostic A/B/D files are **not necessarily recommended**; the Results section states the submission decision.

The final run generated [A: raw-L2 seven-model](artifacts/submission_A.csv), [B: log-L2 seven-model](artifacts/submission_B.csv), and [C: 10% A33 plus 90% A27 with A27 zeros preserved](artifacts/submission_C.csv). It omitted D because an event-adjusted candidate did not merit promotion. C was submitted and scored **0.50732 public** (user-reported). **Keep A27 as the champion; do not submit A33-A or A33-B based on these results.** The final verified run took **229.4 seconds**; peak RAM was unavailable.

## Limitations

The 255-leaf setup is not verified against the original notebook. Existing A15 episode construction and A27 frozen OOF/submission files are required for exact reproduction. Historical films may be left-censored at April 2025; test releases occur in later months than most validation films. A historical “missing transaction” is treated as zero under the competition description. Calendar effects and genre distributions can shift. Local OOF cannot guarantee public or private leaderboard improvement.

## Reproduce

From the repository root, install `requirements.txt`, then run `python notebooks/approach_33/approach_33.py`. The notebook calls the same script and displays the outputs. The script reads supplied CSVs, writes audits and OOF/segment scores, saves seven models, and generates at most four submissions in this folder's `artifacts/`.
