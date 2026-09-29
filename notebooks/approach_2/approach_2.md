# Approach 2

LightGBM (L1 objective, 3 seeds) predicting `total_ticket / scale` for D4-D10, where `scale` is the pair's average D1-D3 sales, so the training loss equals the competition metric.

- **Cases match the test set:** D1 is the first date a movie plays in at least half of its peak cinema count; only pairs with a D3 sale are used; every pair gets all seven D4-D10 rows.
- **Days without sales are zero:** `train.csv` has no zero rows, so missing target days are filled with 0 (31.8% of targets). Days after 2025-09-30 are dropped, not zero-filled.
- **No look-ahead:** cinema statistics for each training movie use only rows dated before its D1. Validation is forward-chaining on release date with a 10-day purge.
- **Calendar:** days to Idulfitri, a school-holiday flag, and a zero prediction for Denpasar on Nyepi (2026-03-19).

Forward-fold MASE 0.380 (0.429 reweighted to the test scale distribution); the (h, dow) median baseline scores 0.415 on the same folds.

Not done: a Lebaran-week uplift (train has no window crossing Ramadan into Lebaran, so the size cannot be validated), a two-stage play/level model, and a CatBoost blend.
