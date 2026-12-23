import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import (CORRUPT_LOG_RATIO, RateModel, daily_market, jump_level, log_rpm,  # noqa: E402
                      prepare, quarter_end_ramp)  # noqa: E402
from predict import chart_rates, city_coordinates, predict_rate  # noqa: E402
from train import ALL_FOLDS, DEV_FOLDS, HOLDOUT_FOLD, metrics, split  # noqa: E402


@pytest.fixture(scope="module")
def labelled():
    return pd.read_csv(ROOT / "data/train_test.csv")


@pytest.fixture(scope="module")
def train(labelled):
    return labelled.sample(8000, random_state=0)


@pytest.fixture(scope="module")
def market(labelled, validation):
    return daily_market(pd.concat([labelled, validation]))


@pytest.fixture(scope="module")
def model(train, market):
    return RateModel().fit(prepare(train, market), log_rpm(train))


@pytest.fixture(scope="module")
def validation():
    return pd.read_csv(ROOT / "data/validation.csv")


def test_quote_signal_is_not_used(model, validation, market):
    changed = validation.assign(quote_signal=999.0)
    assert "quote_signal" not in prepare(validation, market)
    assert (predict_rate(model, validation, market) == predict_rate(model, changed, market)).all()
    assert len(predict_rate(model, validation.drop(columns="quote_signal"), market)) == len(validation)


def test_weight_sign_is_ignored(model, validation, market):
    flipped = validation.assign(weight=-validation["weight"])
    assert (predict_rate(model, validation, market) == predict_rate(model, flipped, market)).all()


def test_unseen_cities_and_missing_inputs_get_sane_rates(model, train, validation, market):
    known = set(train["pickup"]) | set(train["delivery"])
    new = ~validation["pickup"].isin(known) | ~validation["delivery"].isin(known)
    assert new.any() and validation["market_index"].isna().any()
    per_mile = predict_rate(model, validation, market) / validation["distance"]
    assert np.isfinite(per_mile).all()
    assert per_mile.between(1, 5).all()


def test_corrupted_labels_do_not_move_the_fit(train, validation, market):
    y = log_rpm(train)
    base = RateModel().fit(prepare(train, market), y)
    good = np.flatnonzero(base.kept_)[:100]
    broken = y.copy()
    broken.iloc[good] += np.log(4)
    refit = RateModel().fit(prepare(train, market), broken)
    assert not refit.kept_[good].any()
    shift = refit.predict(prepare(validation, market)) - base.predict(prepare(validation, market))
    assert np.abs(shift).max() < 0.01


def test_quarter_end_ramp():
    dates = pd.Series(pd.to_datetime(["2025-12-31", "2025-12-17", "2025-12-03", "2025-10-01"]))
    assert quarter_end_ramp(dates).tolist() == [1.0, 0.5, 0.0, 0.0]


def test_output_files_match_the_required_schema():
    template = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    output = pd.read_csv(ROOT / "validation_predictions.csv")
    assert list(output.columns) == ["load_id", "predicted_rate"]
    assert output["load_id"].equals(template["load_id"])
    assert (output["predicted_rate"] > 0).all()
    december = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    assert len(december) == 31 and (december["predicted_rate"] > 0).all()


def test_jumps_carry_into_validation_and_lanes_default_to_zero(labelled, validation, market, model):
    level = jump_level(market)
    steps = level.diff().fillna(0)
    assert [str(d.date()) for d in steps[steps != 0].index] == ["2025-04-16", "2025-07-25", "2025-10-03"]
    assert (level[:"2025-04-15"] == 0).all()
    assert prepare(validation, market)["jump"].eq(level["2025-10-03"]).all()
    with pytest.raises(ValueError):
        prepare(validation)
    X = prepare(validation, market)
    unseen = ~X["lane"].isin(model.lane_effect_.index).to_numpy()
    model.lanes = False
    base = model.predict(X)
    model.lanes = True
    assert unseen.any() and (model.predict(X)[unseen] == base[unseen]).all()


def test_submitted_files_match_the_model(labelled, validation, market):
    model = RateModel().fit(prepare(labelled, market), log_rpm(labelled))
    expected = pd.Series(predict_rate(model, validation, market).to_numpy(), index=validation["load_id"])
    output = pd.read_csv(ROOT / "validation_predictions.csv").set_index("load_id")["predicted_rate"]
    assert (output - expected[output.index]).abs().max() < 0.02
    december = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    rates = chart_rates(model, december, city_coordinates(labelled, validation), market)
    assert (december["predicted_rate"] - rates).abs().max() < 0.02


def test_folds_look_forward_and_the_forecast_is_accurate(labelled, market):
    month = pd.to_datetime(labelled["date"]).dt.month
    for fold in ALL_FOLDS:
        train_rows, test_rows = split(month, *fold)
        assert month[train_rows].max() < month[test_rows].min()
    assert max(m for _, months in DEV_FOLDS for m in months) < min(HOLDOUT_FOLD[1])
    X, y = prepare(labelled, market), log_rpm(labelled)
    error = y[month > 8] - RateModel().fit(X[month <= 8], y[month <= 8]).predict(X[month > 8])
    error = error[error.abs() < CORRUPT_LOG_RATIO]
    assert error.abs().mean() < 0.015 and abs(error.mean()) < 0.01


def test_metrics_on_a_hand_worked_example():
    result = metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert result["mae"] == pytest.approx(15)
    assert result["rmse"] == pytest.approx(250**0.5)
    assert result["mape_pct"] == pytest.approx(10)
    assert result["bias_pct"] == pytest.approx(100 * -10 / 300)
