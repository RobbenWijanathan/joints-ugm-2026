# Approach 3 — CatBoost with opening-demand context

Run [approach_3.ipynb](approach_3.ipynb) from top to bottom. Use Python 3.12 and install the dependencies in this folder's `requirements.txt`; select that environment as the notebook kernel. The local `.venv/` is isolated and ignored by Git.

From the repository root, in the selected environment:

```text
python -m pip install -r notebooks/approach_3/requirements.txt
```

## Method

- One global CPU CatBoost model predicts each D4–D10 horizon directly. It learns `tickets / scale` with MAE, where `scale = max(mean(D1–D3 tickets), 1)`. Predictions are rescaled, clipped at zero, and rounded to ticket counts.
- Inputs: pair-level tickets, occupancy and shows; movie-wide and city-wide D1–D3 opening totals and shares; cinema, city, screening format, age rating, genre, director, calendar and supplied price. Original title IDs are excluded as model inputs.
- Historical D1 is the first observed date of each exact title. Only pairs observed by D3 are selected. Missing transaction dates become zero sales; incomplete D10 windows are excluded. All opening aggregates use observed D1–D3 rows only.
- Fixed settings: seed 2026, 700 trees, depth 6, learning rate 0.04, L2 regularization 8, four CPU threads. No validation-driven tuning or early stopping.

## Validation

Three expanding checks begin on 15 June, 15 July and 15 August 2025. The validation periods contain different films. Standard, IMAX and 3D titles of the same film stay together, and all fitting targets must precede the cutoff.

A reconstruction of Approach 0's HGB configuration runs on the same rows inside this notebook. It imports no other approach and gives a fair reference even when format grouping changes the split. Scores are reported overall, by horizon, and by D1–D3 sales scale.

**Measured scores:** pending execution. These are local estimates; opening-date approximation, dataset-boundary movies and seasonal shift remain limitations.

## Artifacts

Everything is written to `artifacts/` inside this folder:

- `approach_3_submission.csv`: official `id,total_ticket` format, sample ID order.
- `approach_3.cbm`: final CatBoost model; reloaded predictions are checked against the original.
- `validation_folds.csv`, `validation_predictions.csv`, `validation_by_horizon.csv`, `validation_by_scale.csv`: recorded holdout results.
- `test_predictions.csv`: prediction audit with movie, cinema, date, horizon and scale.
- `feature_importance.csv` and two PNG charts: model usage and horizon errors.
- `run_summary.json`: parameters, feature order, environment versions, scores and source-file hashes.
