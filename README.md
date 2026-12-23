# Freight Rate Prediction

This repository predicts posted freight rates for 12,000 loads in November and December 2025, using 48,000 labelled loads from January to October. The model is a ridge regression on log rate per mile. It uses smooth terms for distance, weight and location, plus `market_index`, a linear trend, a rise into each quarter end, a term for sudden market jumps and a small correction for each lane.

The full write-up is in [reports/report.pdf](reports/report.pdf). The original brief is in `freight-rate-ml-assessment-1-.pdf`, and its instructions are [summarised below](#original-challenge-instructions).

## Results

Mean absolute error (MAE), training on past months and testing on the next two:

| Test period | Clean rows | All rows |
|---|---|---|
| Four development folds, April to August | $29.86 | $81.96 |
| September–October (**post-hoc**, see below) | $28.33 | $84.54 |

"Clean" leaves out test rows whose posted rate is more than about 1.5× above or below a reference model fitted on that fold's training rows. Just over 1% of labels are wrong by a factor of two or more, and they account for the gap.

No score for the final model is an untouched estimate. The model changed twice (all figures are clean MAE):

1. I started with an annual cycle because January to August looked like a yearly cycle, and I fixed that choice before scoring September–October. A flat level scored slightly better on the development folds ($35.17 against $35.39). The annual cycle then scored $67.60 on September–October and predicted 2.7% too low.
2. I switched to a linear trend, which scored $35.32 there and $36.72 on the development folds.
3. After a review of all ten months, I added lane corrections and the market-jump term. That gives the scores in the table.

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
| `python src/scan_params.py` | Optional. Development-fold scan of the ramp length and spatial scale, a few seconds. | Prints only |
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
tests/test_pipeline.py       quote_signal, cleaning, unseen cities and lanes, jump dates, fold order,
                             forward accuracy, metrics, and both prediction files matched to the model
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
- **Lane effects**: each pickup–delivery pair gets its average training error, shrunk towards zero. Unseen lanes get no correction.
- **Market jumps**: `market_index` jumps on 16 April, 25 July and 3 October, and rates move further than its usual slope predicts. One extra term carries the running total of those jumps.

## Limits

- No labelled period is left that I have not already looked at.
- If the January–October patterns continue, the November–December level could still be off by about 1%. If they do not, it could be worse: my first model missed September–October by 2.7%. In testing, the bias in a single month ranged from −0.50% to +0.30% on clean rows, but the model's terms were chosen after seeing those months.
- The jump effect rests on three jumps, and dating a jump uses up to six later days of `market_index`.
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
