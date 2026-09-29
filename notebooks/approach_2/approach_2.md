# Approach 2

LightGBM (L1 objective, 3 seeds) predicting `total_ticket / scale` for D4-D10, where `scale` is the pair's average D1-D3 sales, so the training loss equals the competition metric.

- **Cases match the test set:** D1 is the first date a movie plays in at least half of its peak cinema count; only pairs with a D3 sale are used; every pair gets all seven D4-D10 rows.
- **Days without sales are zero:** `train.csv` has no zero rows, so missing target days are filled with 0 (31.8% of targets). Days after 2025-09-30 are dropped, not zero-filled.
- **No look-ahead:** cinema statistics for each training movie use only rows dated before its D1. Validation is forward-chaining on release date with a 10-day purge.
- **Calendar:** days since Idulfitri (post-Eid only, since train has no pre-Lebaran dates), a school-holiday flag, days to the next/previous holiday, day-off block length and position, and a zero prediction for Denpasar on Nyepi (2026-03-19). Six of the seven test-period holidays never occur in train, so only generic holiday features can transfer.

Forward-fold MASE 0.3756 (0.4241 reweighted to the test scale distribution); the (h, dow) median baseline scores 0.415 on the same folds. Generic holiday features improved it from 0.3799.

Not done: a Lebaran-week uplift (train has no window crossing Ramadan into Lebaran, so the size cannot be validated), a two-stage play/level model, and a CatBoost blend.
