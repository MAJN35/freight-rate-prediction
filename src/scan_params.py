"""Development-fold scan behind RAMP_DAYS and spatial_scale (Sep-Oct is not used).

    python src/scan_params.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import CORRUPT_LOG_RATIO, RateModel, log_rpm, prepare, quarter_end_ramp
from train import DEV_FOLDS, ROOT


def dev_mae(data: pd.DataFrame, ramp_days: int = 28, spatial_scale: float = 8.0) -> float:
    """Mean clean-row MAE ($) over the development folds."""
    date = pd.to_datetime(data["date"])
    X, y = prepare(data).assign(ramp=quarter_end_ramp(date, ramp_days)), log_rpm(data)
    reference = prepare(data)
    scores = []
    for last, months in DEV_FOLDS:
        fit, test = date.dt.month <= last, date.dt.month.isin(months)
        pred = RateModel(spatial_scale=spatial_scale).fit(X[fit], y[fit]).predict(X[test])
        # Same clean-row mask for every setting: the default model's residuals.
        ref = RateModel().fit(reference[fit], y[fit]).predict(reference[test])
        clean = np.abs(y[test] - ref) < CORRUPT_LOG_RATIO
        error = np.exp(pred) * data.loc[test, "distance"] - data.loc[test, "posted_rate"]
        scores.append(error[clean].abs().mean())
    return float(np.mean(scores))


def main() -> None:
    data = pd.read_csv(ROOT / "data/train_test.csv")
    data = data[pd.to_datetime(data["date"]).dt.month <= 8]
    for days in (14, 21, 25, 28, 31, 35, 42):
        print(f"ramp_days={days:<3} dev MAE ${dev_mae(data, ramp_days=days):.2f}")
    for scale in (5.0, 8.0, 12.0):
        print(f"spatial_scale={scale:<4g} dev MAE ${dev_mae(data, spatial_scale=scale):.2f}")


if __name__ == "__main__":
    main()
