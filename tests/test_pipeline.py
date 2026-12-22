import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import RateModel, log_rpm, prepare, quarter_end_ramp  # noqa: E402
from predict import predict_rate  # noqa: E402


@pytest.fixture(scope="module")
def train():
    return pd.read_csv(ROOT / "data/train_test.csv").sample(8000, random_state=0)


@pytest.fixture(scope="module")
def model(train):
    return RateModel().fit(prepare(train), log_rpm(train))


@pytest.fixture(scope="module")
def validation():
    return pd.read_csv(ROOT / "data/validation.csv")


def test_quote_signal_is_not_used(model, validation):
    changed = validation.assign(quote_signal=999.0)
    assert "quote_signal" not in prepare(validation)
    assert (predict_rate(model, validation) == predict_rate(model, changed)).all()
    assert len(predict_rate(model, validation.drop(columns="quote_signal"))) == len(validation)


def test_weight_sign_is_ignored(model, validation):
    flipped = validation.assign(weight=-validation["weight"])
    assert (predict_rate(model, validation) == predict_rate(model, flipped)).all()


def test_unseen_cities_and_missing_inputs_get_sane_rates(model, train, validation):
    known = set(train["pickup"]) | set(train["delivery"])
    new = ~validation["pickup"].isin(known) | ~validation["delivery"].isin(known)
    assert new.any() and validation["market_index"].isna().any()
    per_mile = predict_rate(model, validation) / validation["distance"]
    assert np.isfinite(per_mile).all()
    assert per_mile.between(1, 5).all()


def test_corrupted_labels_do_not_move_the_fit(train, validation):
    y = log_rpm(train)
    base = RateModel().fit(prepare(train), y)
    good = np.flatnonzero(base.kept_)[:100]
    broken = y.copy()
    broken.iloc[good] += np.log(4)
    refit = RateModel().fit(prepare(train), broken)
    assert not refit.kept_[good].any()
    shift = refit.predict(prepare(validation)) - base.predict(prepare(validation))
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
