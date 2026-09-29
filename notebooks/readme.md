# Experiment index

Each folder is one modeling experiment. Update its score only after running the notebook on the same validation definition.

| Approach | Status | Model / strategy | Validation MASE ↓ | Notes |
| --- | --- | --- | ---: | --- |
| [0](approach_0/approach_0.md) | Implemented | Histogram gradient boosting on D1–D3 and calendar features | 0.909230 | Later movies held out; 9-day target purge. |
| [1](approach_1/approach_1.md) | Planned | Richer movie and cinema features | — | No implementation yet. |
| [2](approach_2/approach_2.md) | Implemented | Hurdle (P(sales>0)) + quantile HGB median on test-matched cases | 0.3530 (latest-20% holdout); 0.5202 pooled 5-block CV | Different cases from Approach 0 (D3-sale pairs, outage weeks removed), so not comparable with its score. Wed–Fri starts: 0.2723 holdout / 0.3636 CV. |
| [3](approach_3/approach_3.md) | Planned | Stronger validation and tuning | — | No implementation yet. |
| [4](approach_4/approach_4.md) | Planned | Ensemble | — | No implementation yet. |
