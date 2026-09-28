# JOINTS 2026 Data Science Competition

This repository contains our work for the JOINTS 2026 cinema ticket forecasting competition. The task is to predict daily `total_ticket` for each movie and cinema-cluster pair on days **D4-D10**, using the observed sales history from **D1-D3**.

The Kaggle elimination round runs from **28 September to 12 October 2026**. Read the [competition brief](docs/competition-brief.md), [15-day project plan](docs/timeline.md), and [experiment index](notebooks/readme.md) before starting an experiment.

## Setup

Use Python 3.11 or newer. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

- PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install dependencies with `python -m pip install -r requirements.txt`.

The organizer datasets are stored in `dataset/` and tracked in this repository so every teammate uses the same inputs. Do not rename or modify the original CSV files. Store derived datasets under `dataset/processed/` with descriptive names.

## Repository structure

| Path | Contents |
| --- | --- |
| `dataset/` | Original organizer CSVs and derived datasets. |
| `notebooks/` | One numbered folder per modeling approach, with its notebook and short notes. |
| `src/` | Reusable data preparation, feature, metric, and modeling code. |
| `models/` | Saved trained models associated with submission candidates. |
| `outputs/` | Predictions, evaluation results, and Kaggle submission files. |
| `figures/` | Selected charts for the notebook and finalist presentation. |
| `reports/` | Decision notes and, if qualified, the final presentation. |
| `docs/` | Competition summary, rules, and project timeline. |

## Team workflow

1. Choose a small task from the team issue list and create a short branch such as `analysis/weekend-patterns` or `feature/validation`.
2. Use one primary owner per approach to reduce merge conflicts. Keep its notebook and notes in `notebooks/approach_n/`, then update `notebooks/readme.md` with its status and validation score.
3. Record the input files, seed, validation split, features, model settings, and local MASE for every experiment.
4. Keep reusable logic in `src/`. Notebooks should focus on the experiment, explanation, and results.
5. Use matching names for submission and model artifacts, such as `approach_0_submission.csv` and `approach_0.pkl`.
6. Open a pull request and ask another teammate to review it before merging into `main`.

Datasets and useful artifacts are committed for collaboration. Avoid committing duplicate, temporary, or obsolete files. Standard GitHub repositories reject individual files larger than 100 MB, so use Git LFS or another agreed storage method if an artifact exceeds that limit.

## Competition requirements

- The submission file must contain exactly `id,total_ticket` and preserve the IDs and row order from `sample_submission.csv`.
- The custom MASE metric is lower-is-better and scales each error using that movie-cluster pair's average D1-D3 ticket sales, with a minimum scale of 1.
- The elimination score consists of **90% Kaggle leaderboard score and 10% notebook assessment**.
- Kaggle submissions are limited to **three per day**.
- External datasets are prohibited. Public pretrained models are allowed only when their source and use are documented.
- Every randomized step must use a fixed seed. The final notebook must run from start to finish and reproduce the submitted predictions.
- The organizer upload requires the final `.ipynb` notebook and a model file no larger than **200 MB**.

Before the deadline, rerun the final notebook in a clean environment, verify the submission schema and row count, confirm the saved model matches the selected submission, and upload early. Check the live competition page for the exact closing time because the supplied guidebook states only the date.
