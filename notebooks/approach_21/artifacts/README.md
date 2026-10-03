# Approach 21 artifacts

Start with **results.md** and **ablation.csv**. Local validation scores are not public leaderboard scores.

| Files | Purpose |
|---|---|
| `submission_A.csv` | Standalone distilled MLP; diagnostic candidate. |
| `submission_B.csv` | Recommended first trial: 80% A15-B + 20% distilled MLP, champion zeros preserved. |
| `submission_C.csv` | 70% A15-B + 30% distilled MLP; second trial only if B improves publicly. |
| `submission_checks.csv` | IDs, row counts, zeros, changed rows and hashes. |
| `run_summary.json`, `run.log` | Configuration, selection, execution record. |
| `teacher_training_oof.csv`, `chronology_audit.csv` | Causal soft labels and purged fitting cutoffs. Burn-in targets remain missing. |
| `reliability_chronology.csv` | Earlier teacher-error statistics used for trust weights. |
| `privileged_audit.json`, `privileged_correlation_*.csv` | Operational-variable and approximate capacity-identity diagnostics. |
| `feature_contract.json`, `feature_importance.csv` | Explicit student/teacher inputs and GBDT gain importance. |
| `ablation.csv`, `segment_scores.csv`, `error_correlation.csv` | All candidates, folds, horizons, scale/history/city/operational segments and error diversity. |
| `paired_film_uncertainty.csv` | Descriptive paired film-bootstrap intervals on selection folds; no correction for model selection. |
| `oof_predictions.csv`, `test_predictions.csv` | Unrounded prediction panels. Teacher columns occur only in historical OOF. |
| `neural_training.csv` | Inner chronological cutoffs and selected epochs; outer validation does not stop training. |
| `gbdt_models/` | Best GBDT student's seven LightGBM models (a comparison model). |
| `mlp_models/mlp_distilled/` | Selected student's NumPy weights and feature transform. |
| `mlp_models/mlp_normal/` | Matching neural baseline's weights and transform. |
| `input_fingerprints.json` | Exact data and read-only comparator dependencies. |
| `score_comparison.png`, `lambda_comparison.png` | Measured local results. |

For B/C, prediction requires the saved A15-B anchor plus the MLP. A21 does not replace or retrain that anchor. The script/notebook reproduce features, models and files; the model weights alone are not a complete submission pipeline. MLP inference uses two BLAS threads to match the verified numerical path.

No teacher model or real future operations are needed at competition inference.
