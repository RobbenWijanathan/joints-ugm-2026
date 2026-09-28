# 15-day elimination plan

**Day 1 = 28 September 2026; Day 15 = 12 October 2026.** Assign an owner to each deliverable in GitHub issues. Run Kaggle submissions only after local validation; the limit is three per day. Reserve the final day for verification and upload, because the official closing hour is not stated in the supplied guidebook.

| Day / date | Focus | Exit artifact |
| --- | --- | --- |
| 1 · Sep 28 | Read brief, rules, data dictionary; assign owners and agree on workflow. | Shared problem definition and issue list. |
| 2 · Sep 29 | Inspect schemas, keys, dates, missing values, duplicates, and D1-D3/test coverage. | Data audit and leakage risks. |
| 3 · Sep 30 | Define historical pseudo-test windows and the exact custom MASE calculation. | Validation design with a fixed seed. |
| 4 · Oct 1 | Prepare historical movie-cluster-day panels and legitimate zero-sale rows. | Reusable clean training/validation tables. |
| 5 · Oct 2 | EDA: sales scale, day offsets, cluster/city differences, calendar effects, and sparse pairs. | Focused plots and hypotheses. |
| 6 · Oct 3 | Build simple baselines using D1-D3 level and historical day profiles. | First trustworthy local MASE. |
| 7 · Oct 4 | Review baseline errors by movie, cluster, day, and low-sales pairs; check validation realism. | Error table and prioritized improvements. |
| 8 · Oct 5 | Add time, weekend/holiday, location, price, and movie metadata features that exist at prediction time. | Documented feature set. |
| 9 · Oct 6 | Train a first stronger model; compare fairly against the same split and baseline. | Experiment log and candidate model. |
| 10 · Oct 7 | Test a small number of targeted alternatives or per-day adjustments. | Ranked experiments; no leaderboard-only tuning. |
| 11 · Oct 8 | Stress-test across additional historical windows and cold/sparse groups; inspect zeros and nonnegative predictions. | Robustness results and selected approach. |
| 12 · Oct 9 | Generate candidate predictions, verify IDs/rows/schema, and use a limited Kaggle submission to compare with local validation. | Submission candidate with tracked model/notebook version. |
| 13 · Oct 10 | Freeze the main approach; create clean figures, notebook narrative, and concise findings. | Draft reproducible notebook and visuals. |
| 14 · Oct 11 | Have a teammate rerun from a clean environment, validate model size and exact CSV, and prepare organizer upload. Outline finalist slides from the same visuals. | Reviewed final package and backup candidate. |
| 15 · Oct 12 | Recheck score, seed, file contents, submission quota, and website upload; submit early and confirm receipt before the live deadline. | Kaggle submission plus required notebook/model upload. |

If selected on 23 October, use 25-31 October to convert the analysis into the required PDF/PPTX final presentation and rehearse the 1 November in-person presentation and Q&A.
