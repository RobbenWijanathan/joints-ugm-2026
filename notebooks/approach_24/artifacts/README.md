# Approach 24 artifacts

Read [results.md](results.md) first. This approach evaluates a structural model; it produced **no submission CSV**, because none of the blends passed the predefined ticket-error gates.

| Artifact | Contents |
|---|---|
| `capacity_audit.json`, `capacity_audit_rows.csv` | D1–D3 capacity stability and an explicitly unavailable future-operations audit. |
| `operation_audit.json` | Activity, show-count and occupancy accuracy versus causal baselines. |
| `error_decomposition.csv` | Ticket error on zero-sale versus positive-sale rows. |
| `chronology_audit.csv`, `feature_contract.json` | Film cutoffs and allowed inference inputs. |
| `ablation.csv`, `segment_scores.csv`, `error_correlation.csv` | Ticket candidates, horizons/scales and signed-error diversity. |
| `oof_predictions.csv`, `test_predictions.csv` | All unrounded validation and test forecasts. Test predictions are research output, not recommended submissions. |
| `models/` | Seven LightGBM models each for activity, conditional shows and conditional occupancy. Reloaded inference was checked against the run's test predictions. |
| `feature_importance.csv`, `input_fingerprints.json` | Model gain importance and exact read-only input hashes. |
| `ticket_comparison.png` | Local ticket-score comparison. |
| `run_summary.json`, `submission_checks.csv` | Decision and empty checked submission manifest. |

All files come from `approach_24.py` or its matching notebook. No AutoML was used.
