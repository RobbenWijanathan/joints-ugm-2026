# Experiment index

Each folder is one modeling experiment. Update its score only after running the notebook on the same validation definition.

| Approach | Status | Model / strategy | Validation MASE ↓ | Notes |
| --- | --- | --- | ---: | --- |
| [0](approach_0/approach_0.md) | Implemented | Histogram gradient boosting on D1–D3 and calendar features | 0.909230 | Later movies held out; 9-day target purge. |
| [1](approach_1/approach_1.md) | Planned | Richer movie and cinema features | — | No implementation yet. |
| [2](approach_2/approach_2.md) | Planned | Alternative model | — | No implementation yet. |
| [3](approach_3/approach_3.md) | Planned | Stronger validation and tuning | — | No implementation yet. |
| [4](approach_4/approach_4.md) | Planned | Ensemble | — | No implementation yet. |
| [27](approach_27/approach_27.md) | Submitted | Rolling-window direct tickets + frozen A15-B blend | 0.892157 | Public 0.50565; five-fold ordinary OOF shown at left. |
