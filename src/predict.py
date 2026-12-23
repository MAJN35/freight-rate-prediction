"""Refit the chosen model on all labelled loads and write both prediction files.

    python src/predict.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import RateModel, daily_market, log_rpm, prepare

ROOT = Path(__file__).resolve().parents[1]


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) row per city, from the pickup and delivery columns."""
    ends = [f[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            for f in frames for end in ("pickup", "delivery")]
    return pd.concat(ends).drop_duplicates("city").set_index("city")


def predict_rate(model: RateModel, loads: pd.DataFrame, market=None) -> np.ndarray:
    return (np.exp(model.predict(prepare(loads, market))) * loads["distance"]).round(2)


def chart_rates(model: RateModel, chart: pd.DataFrame, cities: pd.DataFrame, market) -> pd.Series:
    """Rates for the December chart rows, which lack coordinates and market_index."""
    loads = chart.astype({"distance": float, "weight": float})
    for end in ("pickup", "delivery"):
        loads[[f"{end}_lat", f"{end}_lon"]] = cities.loc[loads[end]].to_numpy()
    return predict_rate(model, loads, market)


def main() -> None:
    train = pd.read_csv(ROOT / "data/train_test.csv")
    validation = pd.read_csv(ROOT / "data/validation.csv")
    market = daily_market(pd.concat([train, validation]))
    model = RateModel().fit(prepare(train, market), log_rpm(train))
    print(f"Fitted on {model.kept_.sum():,} loads; dropped {(~model.kept_).sum()} corrupted labels")

    template = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    rates = pd.Series(predict_rate(model, validation, market).to_numpy(), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(rates)
    template.to_csv(ROOT / "validation_predictions.csv", index=False, float_format="%.2f")

    chart_path = ROOT / "data/december_chart_inputs.csv"
    chart = pd.read_csv(chart_path, dtype=str)  # keep the original text of other columns
    cities = city_coordinates(train, validation)
    chart["predicted_rate"] = chart_rates(model, chart, cities, market).map("{:.2f}".format)
    chart.to_csv(chart_path, index=False)


if __name__ == "__main__":
    main()
