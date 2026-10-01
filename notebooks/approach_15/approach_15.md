# Approach 15 — test-matched domain adaptation and canonical launch curves

## Run

From the repository root, run `python -m pip install -r notebooks/approach_15/requirements.txt` and `python notebooks/approach_15/approach_15.py`, or execute the expanded notebook. The script reads the seven organizer CSVs, tracked frozen Approach 9 predictions, and the copied A12-B reference in its own `artifacts/`; it writes only to that folder and uses seed 2026. It was run end to end with Python 3.14.5, pandas 3.0.3, LightGBM 4.6.0, and scikit-learn 1.9.0.

The official local metric is mean `abs(actual_tickets - predicted_tickets) / max(mean(D1:D3 tickets), 1)` over target rows; lower is better. The domain-weighted metric is a diagnostic, not the official competition score.

## Episode and shift audit

Canonical titles are uppercased, whitespace-normalized, and stripped only of terminal `(2D)`, `(3D)`, `(IMAX 2D)`, or `(IMAX 3D)`. Every resulting key matches a unique `movies.csv` `original_title`; no fuzzy matches or unrelated titles are merged. Exact D1 is the first recorded day for a title. Canonical D1 is the first day across its safe format variants. The canonical model also pools D1–D3 movie context across formats.

**Canonical D1 changes 17 historical title openings in 14 film groups**; the largest difference is 23 days for *How to Train Your Dragon* formats. All 15 multiformat test groups share one inferred D1. Historical complete D1–D3 pair histories are **34.86% exact** and **33.56% canonical**, versus **91.14% test**. A nine-statistic, log-scaled profile distance is 0.1703 exact versus 0.1688 canonical: a negligible canonical advantage that does not survive model validation. The canonical standalone model scores 1.0868 on the latest fold versus 0.9614 for the selected exact-title model. The final candidates therefore use exact D1.

A film-group-held-out train-versus-test LightGBM classifier using inference-time covariates reaches **0.9532 AUC**. Calendar month/day and specific holiday name are excluded so the classifier cannot simply identify the date range. The largest PSI shifts include movie D1 shows, D1 active cinemas, opening weekday, movie D1 occupancy, and D1 active cities. The classifier's strongest split features include movie occupancy on D1–D3, active cinemas on D3, D1 shows, and target weekday. See `distribution_shift.csv` and `domain_importance.csv` for full rankings. High AUC confirms severe input shift, not that importance weighting will improve forecasts.

## Models and validation

Five expanding chronological folds start 15 May, 1 June, 15 June, 15 July, and 15 August 2025. A film enters fitting only after its D10 target; all formats remain in one validation group. Folds 1–4 select candidates. Fold 5 provides a late-period diagnostic. Historical cinema/city, weekday, and opening-scale priors use only completed earlier films, with support counts and global shrinkage.

Seven separate LightGBM conditional-median regressors predict D4–D10 for each direct candidate. The small parameter comparison tests 9, 15, and 23 leaves. Other ablations test domain weights clipped at 3/5/10, complete-history cases, keeping the most test-like 90/75/50% of history, a D3 continuation target, a positive-demand median plus zero classifier at 0.40–0.60 thresholds, and a separate movie-total forecast distributed by D3, weighted D1–D3, or smoothed cinema shares. The D3 ratio target is unstable and should not be submitted.

| Candidate | Ordinary OOF | Complete OOF | Domain-weighted OOF | Latest fold | Error corr. with A9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Approach 9 frozen | 0.9225 | 0.4019 | 0.5298 | **0.8661** | 1.000 |
| Best new single: exact, top 90% test-like | 0.9742 | 0.4375 | 0.5591 | 0.9614 | 0.995 |
| Canonical D1, normalized target | 0.9799 | 0.4936 | 0.5997 | 1.0868 | 0.995 |
| Hurdle threshold 0.40 | 0.9840 | 0.4692 | 0.5884 | 1.0003 | 0.990 |
| Movie total × smoothed share | 1.0184 | 0.4952 | 0.5876 | 1.0271 | **0.907** |
| A9 + 40% movie expert, preserving A9 zeros | **0.9070** | **0.3931** | **0.5226** | 0.8663 | 0.995 |

The blend weights use only strict folds 1–4 OOF predictions. The movie expert's lower error correlation adds diversity; the final blend still correlates highly with A9. The late fold differs from A9 by just +0.0003 MASE, well within practical uncertainty. During development, that fold exposed that an ordinary convex blend turns many A9 zero predictions positive. We then added the zero-preserving blend design and inspected the fold again. **Its score is therefore a development diagnostic, not an untouched confirmation.** No Kaggle score chose a parameter.

The closest historical proxy is the later-film population with complete openings, supplemented by domain-weighted OOF. The actual test distribution remains substantially different, so none of these local scores establishes a likely public gain.

## Public-score diagnostic

Known public MASE: Approach 0 **0.54384**, Approach 9 **0.51756** (current best), Approach 12-B **0.52650**. A9 and A12-B differ on 42,235 test rows, by 25.74 tickets on average; only 40 rows flip zero status. Changes concentrate in openings above 200 tickets (mean absolute difference 75.58) and large cities, especially Jakarta. This describes predictions only; hidden errors and causes cannot be identified from three public scores.

## Submission pack

All files contain exactly 72,611 sample IDs in order, finite nonnegative ticket counts, and no missing values.

| File | Strategy | Test zero rate | Latest-fold MASE |
| --- | --- | ---: | ---: |
| `submission_A.csv` | Best standalone Approach 15 direct model | 10.38% | 0.9614 |
| `submission_B.csv` | 60% A9 + 40% movie total/share, preserving A9 zeros | 40.73% | 0.8663 |
| `submission_C.csv` | Hurdle model, zero threshold 0.40 | 48.60% | 1.0003 |

**If testing one new submission, try B first.** It is distinct from A9, keeps A9's zero decisions, and has the strongest complete/domain-weighted validation among the new files. It does **not** beat A9 on the late fold; if submissions are scarce, retaining the already scored A9 file is safer. Relative to Approach 12-B, B changes fewer prediction magnitudes and preserves A9 zeros, which is a plausible robustness argument rather than evidence of a public gain.

## Assumptions and artifacts

Unrecorded transaction days are zero; historical titles already running at the 1 April boundary have approximate D1. Canonical grouping assumes terminal format labels represent one film, but a format preview weeks before general release can make shared D1 misleading. Density-ratio weights are clipped and estimated from cross-fitted domain probabilities, but cannot repair label shift or missing historical support. Training priors are strictly past-only; test movies may still differ in marketing and distribution. The late fold has been inspected during design, so a fresh holdout or public submission is needed to judge generalization.

`artifacts/` contains the title and episode audits, format and covariate distributions, classifier importance/AUC, OOF and slice diagnostics, full ablation table, blend search, public prediction postmortem, run summary, and the three submissions. The script regenerates these files without editing other approaches.
