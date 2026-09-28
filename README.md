# JOINTS 2026 Data Science - Cinema Ticket Forecasting

Forecast daily tickets sold for each movie and cinema cluster on days D4-D10 using the provided D1-D3 history. The elimination round runs **28 September-12 October 2026**. See [competition brief](docs/competition-brief.md) and [15-day plan](docs/timeline.md) before starting analysis.

## Get started

1. Use Python 3.11 or 3.12. Create a virtual environment: `python -m venv .venv`.
2. Activate it (`.venv\Scripts\Activate.ps1` on PowerShell, or `source .venv/bin/activate` on macOS/Linux).
3. Install dependencies: `python -m pip install -r requirements.txt`.
4. Keep the seven organizer CSVs in `dataset/` with their original names. They are local inputs and are ignored by Git. Ask the team lead for access through the official competition channel; do not commit or redistribute them.
5. Start with an assigned notebook in `notebooks/`. Record the validation split, seed, metric, and result for every experiment.

No modeling code is included yet. The first implementation task is a leakage-safe validation split that simulates D1-D3 known and D4-D10 unknown.

## Team workflow

- Open a GitHub issue or agree on a small task, then work on a short branch such as `feature/validation` or `analysis/weekend-patterns`.
- Keep raw inputs in `dataset/`, reusable code in `src/`, and one main experiment per notebook. Name notebooks `01_topic_initials.ipynb`, `02_topic_initials.ipynb`, etc. Avoid editing the same notebook simultaneously.
- Write the seed, input files, validation design, features, model settings, and MASE in the notebook. Commit only notebooks that run cleanly from top to bottom and contain clear explanations and visuals.
- Share results and changes through pull requests; have another teammate review before merging to `main`. Keep final submission candidates and their corresponding notebook/model version identifiable.
- Respect the organizer's **three Kaggle submissions per day** limit, external-data ban, and reproducibility checks. See the brief for details.

## Repository map

| Path | Purpose |
| --- | --- |
| `dataset/` | Organizer CSVs, local processed data, and schema notes. CSVs are ignored. |
| `notebooks/` | EDA, validation, experiments, and final reproducible notebook. |
| `src/` | Reusable preparation, feature, metric, and modeling code when implemented. |
| `models/` | Local trained model files; ignored by Git. |
| `outputs/` | Local predictions and submission CSVs; ignored by Git. |
| `figures/` | Selected charts for the notebook and possible finalist presentation. |
| `reports/` | Submission notes and, if qualified, the presentation deck. |
| `docs/` | Competition rules and dated work plan. |

## Submission checkpoints

The Kaggle file must have exactly `id,total_ticket` in the sample submission's row order. The website submission also requires a runnable `.ipynb` notebook and model file (maximum **200 MB**). Set seeds for every randomized step and confirm a clean rerun reproduces the predictions. Check the official Kaggle page and organizer website for the exact closing **time**; the supplied guidebook gives the date but not an hour.
