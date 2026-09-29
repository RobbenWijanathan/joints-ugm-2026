# Approach 2 — zero-inflated (hurdle) median forecast

Run [approach_2.ipynb](approach_2.ipynb) from the repository after installing `requirements.txt` (scikit-learn only; matplotlib for plots). It writes `outputs/submissions/approach_2_submission.csv` and `models/approach_2.pkl` (5 MB).

**Why.** The official MASE divides each error by a fixed per-pair scale, so the best forecast per row is the conditional median. About a third of D4–D10 targets are zero (15% on D4, 57% on D10), and a pair that drops to zero rarely sells again, so the median is often exactly 0.

**Model.**
1. `HistGradientBoostingClassifier` estimates P(y > 0).
2. `HistGradientBoostingRegressor(loss='quantile')` for τ = 0.05 … 0.95 on `log(y / scale)`, fitted on rows with sales; quantiles are sorted to remove crossing.
3. With p0 = 1 − P(y > 0): predict 0 if p0 ≥ 0.5, otherwise the τ* = (0.5 − p0)/(1 − p0) quantile, rounded and non-negative.

Features: D1–D3 tickets, occupancy and shows; ratios and momentum; seats-per-show capacity; the pair's share and rank within its movie's D3 total; horizon, weekday, holiday, D1 weekday and price ceiling. Seed 2026.

**Cases (matched to the test).** D1 is the first day of a movie's first three consecutive sale days (the first train date is often a preview). Pairs need a D3 sale, as every test pair has. Movies whose D1–D10 window touches the June 2025 coverage outage (7–16 June, when as few as 1 cinema reports) are dropped. This gives 179 movies, 6,709 pairs and 46,963 rows. These cases differ from Approach 0's, so scores are not comparable with its 0.909.

**Validation.** Five chronological movie blocks with a 9-day purge, plus a latest-20% holdout. Wed–Fri starts are reported separately because about 80% of test movies start Wed/Thu; the rare Mon/Sat/Sun starts inflate the pooled score.

| Model | Pooled MASE | Wed–Fri starts |
| --- | ---: | ---: |
| Global horizon median | 0.6020 | 0.4524 |
| L1 HGB, Approach-0 features | 0.5417 | 0.3840 |
| L1 HGB, pair features | 0.5212 | 0.3751 |
| L1 HGB + movie/analog/cinema features | 0.5777 | 0.3947 |
| Hurdle + analog/cinema features | 0.5234 | 0.3776 |
| **Hurdle, pair features (final)** | **0.5202** | **0.3636** |

Latest-20% holdout (135 fit / 36 validation movies): hurdle **0.3530** (Wed–Fri 0.2723), against 0.3687 for L1 with Approach-0 features and 0.4541 for the horizon median.

**What did not help.** Movie-level aggregates, kNN analog-movie curves and cinema priors were built fold-safely (leave-one-out inside the fit set) but hurt: with ~130 fit movies the trees memorize a movie's rows. The gain from the hurdle over the best L1 model is real but small; a tau shift, Wed–Fri-only training and test-mix weighting were tried and did not improve the Wed–Fri score.

**Limits.** Christmas/New Year and Idulfitri 2026 lie outside the April–September 2025 training window. Only 179 movies are usable, so more historical cases are the main lever for later approaches. The Kaggle score has not been checked.
