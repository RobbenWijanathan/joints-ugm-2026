# Competition brief

Sources: the three supplied Kaggle-page PDFs (`1.pdf`, `2.pdf`, `3.pdf`), the supplied dataset screenshots, and *GUIDEBOOK DATA SCIENCE.pdf* (especially pp. 6, 10-19). Organizer instructions are summarized here as reference material; this file does not add competition rules.

## Objective

Predict daily `total_ticket` for **D4-D10** for every movie and cinema-cluster pair in `test.csv`, using its recorded **D1-D3** history. The goal is to help cinemas plan screens, showtimes, and operations at a local level. D1-D3 are three consecutive calendar dates shared across clusters for a test movie; D1 is not necessarily the movie's first transaction at every cluster. A target date with no sales has actual ticket count zero.

## Inputs and output

| Organizer file | Rows | Use |
| --- | ---: | --- |
| `train.csv` | 138,959 | Daily transactions from 1 April-30 September 2025; historical data, not a labeled D1-D10 training table. |
| `test_history.csv` | 32,323 | Observed D1-D3 sales for test movies. |
| `test.csv` | 72,611 | Forecast rows: `id`, `movie_title`, `cinema_ids`, `city_name`, `date_show`. Seven D4-D10 rows per movie-cluster pair. |
| `sample_submission.csv` | 72,611 | Submission template with `id,total_ticket`; ticket values are examples only. |
| `movies.csv` | 397 | Metadata: title, age rating, genre, producer, director, writer, casts. |
| `holidays.csv` | 366 | Calendar and holiday information. |
| `ticket_prices.csv` | 207 | City, price ceiling, and weekday/Friday/weekend price category. |

`train.csv` and `test_history.csv` include `date_show`, `cinema_ids`, `city_name`, `movie_title`, `total_ticket`, `occupation_rate`, and `total_show`. `test.csv` contains no target or future occupation/show counts. Build features only from data known at the forecast point; avoid using future outcomes when making historical validation examples.

The Kaggle submission CSV has the columns **`id,total_ticket`** and one prediction for each `test.csv` row. Preserve the sample submission IDs and row order. The elimination-stage organizer upload also requires a **runnable `.ipynb` notebook** and a **model file** (`.pkl`, `.h5`, `.pt`, `.tf`, or another relevant format) of at most **200 MB**. The notebook must explain data acquisition, EDA, preprocessing, modeling, evaluation, and other relevant steps with clear visuals. A separate written report is not specified for this stage. If selected for the final, a `.pdf` or `.pptx` presentation is required by **31 October 2026**.

## Evaluation

The Kaggle metric is a competition-specific **Mean Absolute Scaled Error (MASE)**. For movie-cluster pair `p`, its fixed scale across all seven forecast dates is `s_p = max((D1 + D2 + D3 ticket sales) / 3, 1)`. The score is the mean across all evaluation rows of `abs(actual - predicted) / s_p`; **lower is better**. Elimination scoring is **90% Kaggle leaderboard and 10% notebook**. The top ten teams are determined from the private leaderboard plus notebook assessment, subject to successful reproduction checks. Final-round judging weights are announced at the finalist technical meeting.

## Key rules and dates

- Elimination: **28 September-12 October 2026** on Kaggle; finalist announcement **23 October**; finalist technical meeting **25 October**; offline final **1 November** at FMIPA UGM. The guidebook gives no exact elimination closing time, so verify it on the live competition page.
- Maximum **three Kaggle submissions per day** until the last elimination day.
- Use fixed seeds/random states for every randomized operation. The uploaded notebook must rerun without errors and reproduce the submitted score closely; a large discrepancy may disqualify the team.
- **No external datasets** for training or enrichment. Public pretrained models/weights are allowed if their source and use are explained in the notebook.
- Each team has at most **three members**; each member needs a Kaggle account. Do not share solutions with other teams or plagiarize.
- Finalist teams must pass organizer code verification. Failure to upload required files by the deadline can disqualify a team. The guidebook also lists attendance and presentation obligations for finalists.
