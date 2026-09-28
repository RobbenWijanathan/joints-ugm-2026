# Approach 0 — direct D4–D10 baseline

Run [approach_0.ipynb](approach_0.ipynb) from the repository or any subfolder after installing `requirements.txt`. It reads the sales, test, submission-template, calendar, and price CSVs from `dataset/`, then writes `outputs/submissions/approach_0_submission.csv` and `models/approach_0.pkl`. Movie metadata is reserved for a later approach.

**Training cases:** For each historical movie, D1 is its first recorded date across all cinemas. Use movie–cinema pairs observed on D1–D3, fill absent calendar dates with zero, and predict each of D4–D10. Movies whose D10 exceeds the end of `train.csv` are excluded.

**Model:** One `HistGradientBoostingRegressor` with absolute-error loss predicts tickets divided by the official D1–D3 scale. Inputs are the three days of tickets, occupancy, and shows; their ticket mean/change; forecast horizon; forecast weekday/holiday; and the supplied city ticket-price ceiling. The notebook uses seed `2026` and clips/rounds predictions to nonnegative ticket counts.

**Validation:** Hold out the latest 20% of eligible movies by D1 date. Purge fitting movies whose D4–D10 target dates reach the validation start. Score all seven forecast rows per pair using the official MASE: `mean(abs(actual - prediction) / max(mean(D1:D3 tickets), 1))`.

**Validation MASE:** **0.909230** (lower is better), measured on 46 held-out movies and 5,390 forecast rows. The notebook also prints the score by horizon and permutation feature importance. After validation, it refits the same model on all 227 eligible historical movies for the test submission. Verified with Python 3.14.5, NumPy 2.4.4, pandas 3.0.3, and scikit-learn 1.9.0.

This is a first benchmark. Feature engineering, model comparison, tuning, ensembling, and additional validation windows belong to later approaches.
