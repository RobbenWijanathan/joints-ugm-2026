# Approach 27 — Rolling-window ticket forecast

**Status:** Implemented and submitted. **Public score:** 0.50565 for `artifacts/submission.csv` (user-reported). Previous champion A15-B: 0.50631. Improvement: 0.00066 MASE. The private score is unknown.

## Idea

Use each older film's first three observed calendar days and six later three-day windows as supervised examples. Missing transaction dates are zero-filled. A manually specified LightGBM L1 model predicts D4–D10 ticket sales divided by the preceding three-day mean (minimum scale 1). Release-window examples receive five times the weight of shifted examples. This learns short-term demand changes from more rows while keeping the submission context at age zero. No AutoML or external data is used.

## Validation and decision

Five chronological, film-grouped folds match Approach 15. A fitting film's labels must all precede the validation cutoff. Window features use only the preceding D1–D3 transactions; calendar, metadata, and price information are known at forecast time. The official MASE is evaluated on ticket counts. Folds 1–4 select among the raw model, an anchor-zero version, and fixed 5%, 10%, and 20% zero-preserving blends with frozen A15-B predictions. Fold 5 is an already-inspected diagnostic. Selection must improve ordinary, complete-history, test-domain-weighted, and latest-fold MASE and win at least three folds. Public scores do not select the blend.

See [measured results](artifacts/results.md) for every score, segment, and the final decision. The rolling model alone does not beat A15-B overall; the constrained blend passes the prespecified gate. The public score confirms a small gain on the public split; keep A15-B as a comparison until the private score is known.

## Reproduce

From the repository root, use an environment with `numpy`, `pandas`, `scikit-learn`, `lightgbm`, and `joblib`:

```powershell
python notebooks/approach_27/approach_27.py
```

The script reads the seven supplied CSV files plus frozen Approach 15 OOF and A15-B submission. It writes scores, row-level OOF, segment audits, settings, seven saved final models, and at most one sample-ordered `submission.csv` in `artifacts/`. The notebook calls the same script and displays the audit. Keep the frozen A15 files available for exact reproduction.
