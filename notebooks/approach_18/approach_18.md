# Approach 18 — segment-aware zero-preserving blend

## Run and frozen inputs

From the repository root, install `notebooks/approach_18/requirements.txt` and run `python notebooks/approach_18/approach_18.py`, or execute the expanded notebook. Seed: 2026. The experiment reads the organizer CSVs and the stored Approach 9/15 predictions. Approach 15 did not save its separate movie expert's test predictions, so this script recreates that expert with the unchanged Approach 15 preparation and model code, then saves the result under `artifacts/`. **The original 60% A9 + 40% movie blend, with A9's zero mask and original rounding, matches Approach 15-B on all 72,611 test rows exactly.** Previous approach folders are not edited.

Known public MASE: A9 **0.51756**, A12-B **0.52650**, A15-B **0.50631**. These scores establish A15-B as the anchor; no public score selects an Approach 18 weight.

## What the frozen experts change

The movie expert differs most from A9 on large openings. On test, mean absolute expert difference is **12.6 tickets** at scale ≤50, **35.5** at 50–200, and **122.1** above 200. Jakarta's mean difference is **170.2 tickets**. The segment analysis covers scale, horizon, city, cinema, weekday, genre, D3 occupancy/shows, movie opening total, cinema share, and history completeness. These are differences between predictions, not evidence of hidden test error.

## Validation findings

All blend comparisons use Approach 15's strict chronological OOF predictions. The score is mean `abs(actual - prediction) / max(mean(D1:D3 tickets), 1)`; lower is better. Complete-history and domain-weighted OOF are separate diagnostics. The latest fold starts 15 August 2025. Selection on these same OOF labels is optimistic, and Approach 9's complete-history OOF beats A15-B even though A15-B wins publicly. That mismatch is why the first submission stays close to A15-B.

| Candidate | Movie weight | Ordinary | Complete | Domain | Latest | Folds better than A15-B | Test rows changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A9 | 0 | 0.9108 | 0.3879 | 0.4826 | 0.8661 | 2/5 | 42,057 |
| A15-B anchor | 0.40 | 0.8986 | 0.3936 | 0.4868 | 0.8663 | — | 0 |
| Best fine global | 0.20 | 0.9007 | 0.3886 | 0.4825 | 0.8636 | 2/5 | 41,091 |
| Best scale blend | ≤200: 0.20; >200: 0.10 | 0.9014 | 0.3884 | 0.4825 | 0.8609 | 2/5 | 41,301 |
| Conservative cap | 0.40; movie correction capped at ±200 tickets | **0.8964** | 0.3885 | 0.4822 | **0.8573** | **3/5** | **2,691** |

The best three scale weights are **≤50: 0.20**, **50–200: 0.20**, **>200: 0.10**. The identical first two weights support the simpler two-band version. The full required table, including **all 13 global weights**, fold mean/std, worst fold, horizons beating A15-B, zero rate, and mean absolute test change, is `artifacts/required_candidate_table.csv`. Horizon and scale scores are in `candidate_slices.csv`.

The major-city definition uses the top quartile of unique cinema counts before the first fold: 19 cities. The high-scale major and other groups have 4,501 and 2,016 OOF rows, respectively. A separate city weight does **not** clearly improve the scale model or multiple folds, so no city submission is produced. Broad horizon weights become extreme (often 0 or 0.60) and do not pass stability checks. A depth-2 learned interpolation wins no folds over A15-B and worsens the latest fold to 0.8781; it is discarded.

Of the correction caps, ±200 tickets is the most conservative one passing the predefined fold, horizon, and late-period checks. It changes only 2,691 test rows, by **3.92 tickets on average**, while preserving every A9 zero. Other caps and their scores are saved in `calibration_search.csv`.

## Submission decision

| File | Change from public A15-B | Test zero rate | Mean / median / p95 / p99 tickets | Mean absolute change |
| --- | --- | ---: | --- | ---: |
| `submission_D.csv` | Cap the 40% movie correction at ±200 tickets | 40.73% | 146.5 / 37 / 582.5 / 1,710 | **3.92** |
| `submission_A.csv` | Use 20% movie weight globally | 40.73% | 143.7 / 34 / 582 / 1,719 | 8.55 |
| `submission_B.csv` | Use 20% at scale ≤200 and 10% above 200 | 40.73% | 142.4 / 33 / 579 / 1,723 | 11.85 |

**Try D first.** It is a single interpretable correction to the proven public blend, improves three chronological folds and the latest fold, and leaves 69,920 of 72,611 test predictions unchanged. **If D improves publicly, try A second** to test whether a broader reduction in movie weight generalizes. B is a more exploratory scale hypothesis. All files preserve A9 zero decisions, contain the sample IDs in exact order, and have finite nonnegative ticket predictions.

There is **no `submission_C.csv`**: the brief allows the scale + major-city file only when that interaction has clear support, and it did not. Three files were produced rather than adding an unsupported fourth. None is known to beat 0.50631 publicly; keep A15-B as the established best until a new submission is scored.

## Artifacts and limits

`artifacts/` contains the frozen movie test expert, exact parity result in `run_summary.json`, all weight searches and interaction audits, OOF/test prediction panels, magnitude residuals, the full candidate table, segment deltas, submission manifest, and the three CSVs. Public scores are diagnostic only. OOF labels were used to select weights and caps, so local improvements need public confirmation. The Approach 15 late fold had already been inspected during earlier development and is a diagnostic rather than an untouched holdout.
