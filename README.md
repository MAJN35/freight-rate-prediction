# Freight Rate Prediction

This repository predicts posted freight rates for 12,000 loads in November and December 2025, using 48,000 labelled loads from January to October. The model is a ridge regression on log rate per mile. It uses smooth terms for distance, weight and location, plus `market_index`, a linear trend and a rise into each quarter end.

The full write-up is in [reports/report.pdf](reports/report.pdf). The original brief is in `freight-rate-ml-assessment-1-.pdf`, and its instructions are [summarised below](#original-challenge-instructions).

## Results

Mean absolute error (MAE), training on past months and testing on the next two:

| Test period | Clean rows | All rows |
|---|---|---|
| Four development folds, April to August | $36.72 | $88.72 |
| September–October (**post-hoc**, see below) | $35.32 | $91.46 |

"Clean" leaves out test rows whose posted rate is more than about 1.5× above or below a reference model fitted on that fold's training rows. Just over 1% of labels are wrong by a factor of two or more, and they account for the gap.

The September–October score is not an untouched estimate. My first choice used an annual cycle instead of a trend. It scored $67.60 on those months and predicted 2.7% too low. I switched to the trend after seeing that. On the development folds alone, the trend ($36.72) ranks behind the annual cycle ($35.39) and a flat level ($35.17), so the case for it rests on September–October.

## Setup

I used Python 3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Run these in order. Each command overwrites its existing outputs.

| Command | What it does | Writes |
|---|---|---|
| `python src/audit.py` | Optional. Data checks and figures, about 5 seconds. | `reports/audit.json`, `reports/figures/` |
| `python src/scan_params.py` | Optional. Development-fold scan behind the 28-day ramp and the spatial scale, a few seconds. | Prints only |
| `python src/train.py` | Compares all models on every split, about 1 minute. Not needed for predictions. | `reports/metrics.json` |
| `python src/predict.py` | Fits the final model on all labelled loads and predicts, a few seconds. | `validation_predictions.csv`, `predicted_rate` in `data/december_chart_inputs.csv` |

Then check the files, draw the December chart and run the tests:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest tests
```

`score.py` writes `scorer_results/candidate_december.png`.

To rebuild the report, install LibreOffice and run `python reports/build_report.py`.

## Layout

```
data/                        challenge files
src/features.py              input cleaning, features and the RateModel class
src/train.py                 validation splits and model comparison
src/predict.py               final fit and both prediction files
src/audit.py                 data checks and figures
src/scan_params.py           ramp-length and spatial-scale scan
tests/test_pipeline.py       leakage, cleaning, unseen-city and output-format tests
reports/                     report, metrics, data audit and figures
score.py                     provided scorer, unchanged
scorer_results/              December chart from score.py
validation_predictions.csv   final predictions
```

## Data issues handled

- **`quote_signal` is dropped.** It copies the target in some months, mirrors it in others and is noise in August. It appears to be noise in November and December too.
- **677 corrupted labels** are removed during fitting.
- **Negative weights** become positive. Missing weights get the training median.
- **Missing `market_index`** gets the same-day median.
- **Eight cities appear only in validation**, so location is modelled from coordinates, not city names.

## Limits

- No labelled period is left that I have not already looked at.
- Expect the November–December level to be off by roughly 1–2%. In testing, the bias in a single month ranged from −0.96% to +1.84% on clean rows.
- Ten months of data cannot show yearly seasonality.
- The quarter-end rise is learned from three quarter ends. Applying it to December is an extrapolation.
- Holidays are not modelled.
- The model assumes the day's `market_index` is known at prediction time. The December chart rows have none, so I use the same-day median from `data/validation.csv`. That index, not a weekday feature, causes the weekly wave in the chart.

## Original challenge instructions

1. Train and validate a model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill `predicted_rate` in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Fill `predicted_rate` for every row in `data/december_chart_inputs.csv`.
5. Install the requirements and run `score.py` as shown above. It validates both files and creates `scorer_results/candidate_december.png`.

Submit:

- a GitHub repository with code, dependencies and run instructions
- `validation_predictions.csv`
- a PDF or DOCX report with the validation and data split approach and `candidate_december.png`
- a 2–3 minute Loom video
