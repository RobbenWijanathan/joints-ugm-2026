# Experiment index

Each folder is one modeling experiment. Update its score only after running the notebook on the same validation definition.

| Approach | Status | Model / strategy | Validation MASE ↓ | Notes |
| --- | --- | --- | ---: | --- |
| [0](approach_0/approach_0.md) | Implemented | Histogram gradient boosting on D1–D3 and calendar features | 0.909230 | Later movies held out; 9-day target purge. |
| [1](approach_1/approach_1.md) | Planned | Richer movie and cinema features | — | No implementation yet. |
| [2](approach_2/approach_2.md) | Implemented | Test-matched cases (D3-sale pairs, zero-filled D4-D10) + LightGBM L1 on ticket / scale | 0.3799 | Forward-chaining folds on release date, so not comparable with Approach 0's split; 0.4289 reweighted to the test scale distribution. |
| [3](approach_3/approach_3.md) | Planned | Stronger validation and tuning | — | No implementation yet. |
| [4](approach_4/approach_4.md) | Planned | Ensemble | — | No implementation yet. |
