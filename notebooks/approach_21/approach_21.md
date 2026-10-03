# Approach 21 — Privileged knowledge distillation

**Public anchor:** A15-B = **0.50631**. Lower MASE is better. Results below are local; no Approach 21 public score is available yet.

## Run

From the repository root, install `notebooks/approach_21/requirements.txt` in your Python environment, then run:

```powershell
python notebooks/approach_21/approach_21.py
```

Alternatively, run every cell in `approach_21.ipynb`. Both contain the same pipeline. Python 3.14 was used for verification. The run is CPU-only, uses four threads and seed 2026, and writes only inside this approach. Existing Approach 15 source and saved comparator files are **read-only dependencies**; keep them in the repository. A source hash prevents silently changing the episode construction.

## Experiment

- **Task:** seven daily forecasts, D4–D10, from D1–D3 movie/cinema history.
- **Metric:** `mean(abs(actual - prediction) / max(mean(D1:D3 tickets), 1))`.
- **Student:** seven moderate LightGBM L1 models. Inputs: opening tickets, shows, occupancy, changes, ratios, movie/city aggregates and shares, genre/rating, cinema/city, target calendar and price. Capacity is estimated from opening days only. No future operations, outcomes, title IDs, or unvalidated target priors enter student inputs.
- **Teachers:** T1 adds actual target-day shows; T2 adds actual target-day occupancy; T3 adds both; T4 adds all seven future show and occupancy values. The algebraic capacity reconstruction is an audit, not an extra teacher feature.
- **Training targets:** `lambda * actual_normalized + (1-lambda) * teacher_OOF`, with lambda 1, .9, .8, .7, .6, .5, .3. Lambda 1 is the same-capacity baseline. A second normal baseline uses all eligible historical data to expose any burn-in penalty.
- **Reliability:** shrink teacher influence using average smoothed earlier OOF errors across horizon, scale, history completeness, city volume, D3 occupancy and D3 shows. No current-row residual is used.
- **Neural comparison:** after GBDT distillation passes a 1% selection-improvement gate, compare a normal and dual-MAE distilled NumPy MLP (128 → 64 hidden units; pooled horizons). Use fit-only numeric scaling/one-hot categories, dropout .15, AdamW, and a purged inner chronological split for early stopping. Refit each model on all allowed fitting rows for its selected epoch count.
- **Blends:** A15-B + 10–50% selected student, evaluated both with and without preserving champion zeros. No zero classifier is retuned.

## Leakage controls and selection

1. Build complete historical launch episodes; group film format variants for splitting. Missing transaction dates count as zero; historical D1 approximates launch and may be left-censored on April 1.
2. Produce weekly teacher predictions starting April 15. Teacher fitting film groups must finish D10 **before** the prediction block starts. All variants of a film stay together.
3. Exclude burn-in rows without teacher OOF targets from every matched student, including lambda 1. Never substitute fitted teacher predictions.
4. Evaluate on the same five expanding film folds as earlier approaches. Student fitting labels and the teachers that produced their soft targets precede the outer cutoff.
5. Select teacher/lambda using the average of complete-history and frozen domain-weighted MASE on **folds 1–4**. Evaluate the best uniform candidate against its reliability-weighted version with the same rule. Ordinary MASE and all fold/segment scores remain visible.
6. Fold 5 is excluded from Approach 21 selection, but earlier experiments already inspected it: it is **not a pristine holdout**. Selected OOF results carry model-selection optimism. Domain weighting is a diagnostic using unlabeled test features, not the official leaderboard metric.
7. Final fitting uses causal historical teacher targets. Prediction reads only the student feature allow-list; the test teacher does not exist.

## Research basis and limits

- **Lopez-Paz et al., “Unifying Distillation and Privileged Information”** ([arXiv:1511.03643](https://arxiv.org/abs/1511.03643)): motivates separate teacher/student representations and balancing label imitation. Here lambda denotes the **true-label** weight, opposite to the paper's imitation-weight convention. Under L1 loss, interpolating targets is a practical heuristic, not algebraically equivalent to a weighted sum of two MAE losses.
- **Karlsson et al., “Using Time-Series Privileged Information for Provably Efficient Learning of Prediction Models”** ([arXiv:2110.14993](https://arxiv.org/abs/2110.14993)): benefits depend on structure and assumptions; its Gaussian-linear/Markov guarantees do not establish improvement on cinema demand.
- **Liu et al., “Efficient Multivariate Time Series Forecasting via Calibrated Language Models with Privileged Knowledge Distillation”** ([arXiv:2505.02138](https://arxiv.org/abs/2505.02138)): motivates training-only future information. Its long-history LLM/Transformer architecture is not reproduced for a three-day opening window.

Only the supplied competition data are used. Teacher scores describe an unavailable-information benchmark, not an achievable submission score or a mathematical bound on student performance.

## Artifacts

`artifacts/` contains teacher OOF targets and cutoff audit, feature contracts/importance, privileged-variable correlations, all candidate OOF/test predictions, ablation and segment tables, signed-error correlations, saved final student models, run summary, and 3–4 checked submissions. Teacher predictions are never exported as submissions.

The run results and submission recommendation are recorded in `artifacts/results.md`.

## Current result

T4, lambda **0.50**, is the best GBDT distillation configuration. The **distilled MLP** wins the standalone selection diagnostic. Reliability weighting loses. Distillation improves matched baselines, but standalone predictions still trail the champion on ordinary OOF.

| Candidate | Ordinary OOF | Complete OOF | Domain OOF |
|---|---:|---:|---:|
| A15-B | 0.898637 | 0.393557 | 0.486777 |
| Distilled MLP | 0.949419 | 0.399897 | 0.504677 |
| B: 80% champion + 20% MLP | 0.895213 | 0.384580 | 0.481936 |
| C: 70% champion + 30% MLP | 0.894390 | 0.381135 | 0.480525 |

**Try `artifacts/submission_B.csv` first.** Try C second only if B improves the public champion. A is the standalone diagnostic. No D passed the extra gate. These local gains are modest; they do not demonstrate a sub-0.5 public score. Keep A15-B as champion until a public result improves it.
