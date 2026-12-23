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
RAMP_DAYS = 28  # length of the quarter-end run-up; best of the lengths tested on the development folds
JUMP_SIZE = 0.1  # a change this large in the 7-day mean of market_index is a jump
LANE_PRIOR = 3  # shrinks a lane's mean residual as if it had 3 extra loads at zero
CORRUPT_LOG_RATIO = 0.4  # evaluation only: |log(actual / reference)| above this = bad label
YEAR_START = pd.Timestamp("2025-01-01")


def daily_market(df: pd.DataFrame) -> pd.Series:
    """Median market_index per date (an input covariate, never a label)."""
    return df.groupby(pd.to_datetime(df["date"]))["market_index"].median()


def jump_level(market: pd.Series) -> pd.Series:
    """Running total of the sudden jumps in the daily market_index (0 before the first).

    A jump is a day where the mean of the next 7 days (that day included) differs from the
    mean of the 7 days before by more than JUMP_SIZE; 7 days cancels the weekly wave.
    Dating a jump therefore uses up to 6 later days of the index, but never any rates.
    """
    market = market.asfreq("D").interpolate()
    week = market.rolling(7).mean()
    change = week.shift(-6) - week.shift(1)
    large = change.abs() > JUMP_SIZE
    run = (large != large.shift()).cumsum()[large]
    days = change.abs()[large].groupby(run).idxmax()  # the sharpest day of each run
    return change.where(change.index.isin(days), 0.0).cumsum()


def quarter_end_ramp(date: pd.Series, days: int = RAMP_DAYS) -> pd.Series:
    """0 until `days` before the quarter's last day, then linear up to 1 on it."""
    quarter_end = date.dt.to_period("Q").dt.end_time.dt.normalize()
    return (1 - (quarter_end - date).dt.days / days).clip(lower=0)


def prepare(df: pd.DataFrame, market: pd.Series | None = None) -> pd.DataFrame:
    """Clean raw load rows into numeric model inputs; `market` is the daily index since 1 January."""
    date = pd.to_datetime(df["date"])
    market = daily_market(df) if market is None else market
    if market.index.min() != YEAR_START:
        raise ValueError("market must start on 1 January, or earlier jumps are lost")
    index = df["market_index"] if "market_index" in df else pd.Series(np.nan, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["log_dist"] = np.log(df["distance"])
    out["weight"] = df["weight"].abs() / 1000  # negative weights are sign errors
    out["market"] = index.fillna(date.map(market))
    out["jump"] = date.map(jump_level(market))
    out["equipment"] = df["equipment"]
    out["lane"] = df["pickup"] + " > " + df["delivery"]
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
    jumps:    one shared coefficient on the running total of market_index jumps.
    lanes:    add a small shrunk correction per pickup > delivery lane; unseen lanes get zero.
    """

    def __init__(self, calendar="trend", ramp=True, spatial="surface", clean=True,
                 jumps=True, lanes=True,
                 alpha=1.0, spatial_scale=8.0):
        self.calendar, self.ramp, self.spatial = calendar, ramp, spatial
        self.jumps, self.lanes = jumps, lanes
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
        if self.jumps:
            blocks.append(X[["jump"]].to_numpy())
        return np.hstack(blocks)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RateModel":
        self.weight_fill_ = X["weight"].median()
        design, target = self._design(X, fit=True), np.asarray(y)
        self.mean_ = design.mean(axis=0)
        design = design - self.mean_
        keep = np.ones(len(target), bool)
        # Refit without rows beyond 8 robust standard deviations (~0.14 in log terms).
        # Good rows end near 0.08 and corrupted ones start near 0.8, so the cut is safe.
        for _ in range(4 if self.clean else 1):
            self.ridge_ = Ridge(self.alpha).fit(design[keep], target[keep])
            resid = target - self.ridge_.predict(design)
            resid -= np.median(resid)
            if self.clean:
                keep = np.abs(resid) < 8 * 1.4826 * np.median(np.abs(resid))
        self.kept_ = keep
        # Lane effect: shrunk mean residual of the kept rows; unseen lanes get zero.
        left = pd.Series(target - self.ridge_.predict(design), index=X.index)[keep]
        lane = left.groupby(X["lane"][keep])
        self.lane_effect_ = lane.sum() / (lane.count() + LANE_PRIOR)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted log(rate / mile)."""
        base = self.ridge_.predict(self._design(X) - self.mean_)
        return base + X["lane"].map(self.lane_effect_).fillna(0).to_numpy() if self.lanes else base
