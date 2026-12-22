"""Feature preparation, label cleaning and the log-linear rate model.

Target: y = log(posted_rate / distance).  Effects on rate-per-mile are
multiplicative, so they are additive (and nearly interaction-free) in y.

`quote_signal` is never read here: it is a noisy copy of the target in some
months and unrelated in others (see the ablation in train.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
RAMP_DAYS = 28  # length of the quarter-end run-up; chosen on the development folds
CORRUPT_LOG_RATIO = 0.4  # evaluation only: |log(actual / reference)| above this = bad label
YEAR_START = pd.Timestamp("2025-01-01")


def daily_market(df: pd.DataFrame) -> pd.Series:
    """Median market_index per date (an input covariate, never a label)."""
    return df.groupby(pd.to_datetime(df["date"]))["market_index"].median()


def quarter_end_ramp(date: pd.Series, days: int = RAMP_DAYS) -> pd.Series:
    """0 until `days` before the quarter's last day, then linear up to 1 on it."""
    quarter_end = date.dt.to_period("Q").dt.end_time.dt.normalize()
    return (1 - (quarter_end - date).dt.days / days).clip(lower=0)


def prepare(df: pd.DataFrame, market: pd.Series | None = None) -> pd.DataFrame:
    """Clean raw load rows into numeric model inputs; `market` overrides the daily medians."""
    date = pd.to_datetime(df["date"])
    market = daily_market(df) if market is None else market
    index = df["market_index"] if "market_index" in df else pd.Series(np.nan, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["log_dist"] = np.log(df["distance"])
    out["weight"] = df["weight"].abs() / 1000  # negative weights are sign errors
    out["market"] = index.fillna(date.map(market))
    out["equipment"] = df["equipment"]
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        out[col] = df[col]
    out["day"] = (date - YEAR_START).dt.days
    out["ramp"] = quarter_end_ramp(date)
    return out


def log_rpm(df: pd.DataFrame) -> pd.Series:
    return np.log(df["posted_rate"] / df["distance"])


def _spatial_basis(lat: np.ndarray, lon: np.ndarray, scale: float) -> np.ndarray:
    """Linear terms plus Gaussian bumps on a fixed grid covering the continental US."""
    x, z = (lat - 36) / scale, (lon + 92) / (2 * scale)  # longitude is twice as wide
    centres = [
        (a, b)
        for a in np.arange(26, 47, 0.75 * scale)
        for b in np.arange(-122, -68, 1.5 * scale)
    ]
    bumps = [
        np.exp(-0.5 * (((lat - a) / scale) ** 2 + ((lon - b) / (2 * scale)) ** 2))
        for a, b in centres
    ]
    return np.column_stack([x, z, *bumps])


class RateModel:
    """Ridge regression on log rate-per-mile with outlier-robust fitting.

    calendar: 'none', 'trend', 'frozen' (smooth level held at its last value) or
              'annual' (one 365-day sine/cosine pair).
    spatial:  'surface' (smooth in coordinates, works for unseen cities) or 'none'.
    clean:    drop corrupted labels, using residuals of the training rows only.
    """

    def __init__(self, calendar="trend", ramp=True, spatial="surface", clean=True,
                 alpha=1.0, spatial_scale=8.0):
        self.calendar, self.ramp, self.spatial = calendar, ramp, spatial
        self.clean, self.alpha, self.spatial_scale = clean, alpha, spatial_scale

    def _design(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        dist = X[["log_dist"]].to_numpy()
        weight = X[["weight"]].fillna(self.weight_fill_).to_numpy()
        day = X[["day"]].to_numpy(float)
        if fit:
            spline = dict(knots="quantile", include_bias=False)
            self.dist_spline_ = SplineTransformer(n_knots=8, **spline).fit(dist)
            self.weight_spline_ = SplineTransformer(n_knots=6, **spline).fit(weight)
            self.day_spline_ = SplineTransformer(
                n_knots=4, extrapolation="constant", include_bias=False).fit(day)
        market = X[["market"]].to_numpy()
        equipment = np.column_stack([X["equipment"] == e for e in EQUIPMENT]).astype(float)
        blocks = [
            self.dist_spline_.transform(dist), dist - 6.8,
            self.weight_spline_.transform(weight),
            market, market * (dist - 6.8),
            equipment,
        ]
        if self.spatial == "surface":
            # Pickup and delivery share one surface: their city effects are the same.
            blocks.append(sum(
                _spatial_basis(X[f"{end}_lat"].to_numpy(), X[f"{end}_lon"].to_numpy(),
                               self.spatial_scale)
                for end in ("pickup", "delivery")))
        if self.calendar == "trend":
            blocks.append(day / 365)
        elif self.calendar == "frozen":
            blocks.append(self.day_spline_.transform(day))
        elif self.calendar == "annual":
            angle = 2 * np.pi * day / 365
            blocks += [np.sin(angle), np.cos(angle)]
        if self.ramp:
            blocks.append(X[["ramp"]].to_numpy() * equipment)
        return np.hstack(blocks)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RateModel":
        self.weight_fill_ = X["weight"].median()
        design, target = self._design(X, fit=True), np.asarray(y)
        self.mean_ = design.mean(axis=0)
        design = design - self.mean_
        keep = np.ones(len(target), bool)
        # Refit without rows beyond 8 robust standard deviations (~0.14 in log terms).
        # Good rows end near 0.07 and corrupted ones start near 0.8, so the cut is safe.
        for _ in range(4 if self.clean else 1):
            self.ridge_ = Ridge(self.alpha).fit(design[keep], target[keep])
            resid = target - self.ridge_.predict(design)
            resid -= np.median(resid)
            if self.clean:
                keep = np.abs(resid) < 8 * 1.4826 * np.median(np.abs(resid))
        self.kept_ = keep
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted log(rate / mile)."""
        return self.ridge_.predict(self._design(X) - self.mean_)
