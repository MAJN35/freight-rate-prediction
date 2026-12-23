"""Model comparison with forward-chaining validation; writes reports/metrics.json.

Selection history (also stored in metrics.json):
1. `linear_annual_ramp` was fixed before scoring the Sep-Oct holdout, because January to
   August looked like a yearly cycle. It then under-predicted Sep-Oct badly.
2. `linear_trend_ramp` was adopted after seeing that result.
3. Lane effects and the market-jump term were added after a review of all ten months.
So no score for the final model is an untouched estimate.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from features import CORRUPT_LOG_RATIO, EQUIPMENT, RateModel, log_rpm, prepare

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
JOBS = min(6, (os.cpu_count() or 2) // 2 or 1)  # x2 threads each
# (last training month, test months): train on everything up to it, test the next two.
DEV_FOLDS = [(3, (4, 5)), (4, (5, 6)), (5, (6, 7)), (6, (7, 8))]
HOLDOUT_FOLD = (8, (9, 10))
ALL_FOLDS = [*DEV_FOLDS, (7, (8, 9)), HOLDOUT_FOLD]  # used after the holdout was spent
FIRST_CHOICE = "linear_annual_ramp"  # fixed before scoring HOLDOUT_FOLD, rejected by it
CHOSEN = "final_trend_jumps_lanes"

STATIC = ["log_dist", "weight", "market", "pickup_lat", "pickup_lon",
          "delivery_lat", "delivery_lon", "equipment"]


class MedianBaseline:
    """Median rate per mile by equipment and distance band."""

    edges = np.log([0, 150, 250, 400, 600, 900, 1300, 2000, 1e5] + np.array(1e-9))

    def _key(self, X):
        return X["equipment"] + pd.cut(X["log_dist"], self.edges, labels=False).astype(str)

    def fit(self, X, y):
        self.table_, self.default_ = y.groupby(self._key(X)).median(), y.median()
        return self

    def predict(self, X):
        return self._key(X).map(self.table_).fillna(self.default_).to_numpy()


class Boosted:
    """Tree boosting on the prepared columns, optionally on RateModel residuals."""

    def __init__(self, columns, kind="hgb", residual=False, clean=True):
        self.columns, self.kind, self.residual, self.clean = columns, kind, residual, clean

    def _frame(self, X):
        F = X[self.columns].copy()
        F["equipment"] = F["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)})
        return F

    def fit(self, X, y):
        self.linear_ = RateModel().fit(X, y)  # also supplies the corrupted-label mask
        keep = self.linear_.kept_ if self.clean else np.ones(len(X), bool)
        target = y - self.linear_.predict(X) if self.residual else y
        if self.kind == "catboost":
            model = CatBoostRegressor(iterations=1200, learning_rate=0.06, depth=6,
                                      random_seed=SEED, thread_count=2, verbose=0,
                                      allow_writing_files=False)
        elif self.residual:
            model = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=100,
                early_stopping=False, random_state=SEED)
        else:
            model = HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                early_stopping=False, random_state=SEED)
        self.model_ = model.fit(self._frame(X)[keep], target[keep])
        return self

    def predict(self, X):
        pred = self.model_.predict(self._frame(X))
        return pred + self.linear_.predict(X) if self.residual else pred


MODELS = {
    "median_baseline": MedianBaseline,
    "linear_basic": lambda: RateModel("none", ramp=False, spatial="none", jumps=False, lanes=False),
    "linear_no_calendar": lambda: RateModel("none", ramp=False, jumps=False, lanes=False),
    "linear_ramp_only": lambda: RateModel("none", jumps=False, lanes=False),
    "linear_trend_ramp": lambda: RateModel(jumps=False, lanes=False),
    "trend_lanes": lambda: RateModel(jumps=False),
    "trend_jumps": lambda: RateModel(lanes=False),
    "final_trend_jumps_lanes": RateModel,
    "final_but_annual": lambda: RateModel("annual"),
    "final_but_flat": lambda: RateModel("frozen"),
    "catboost_day_ramp_jump": lambda: Boosted(STATIC + ["day", "ramp", "jump"], "catboost"),
    "flat_lanes": lambda: RateModel("frozen", jumps=False),
    "annual_lanes": lambda: RateModel("annual", jumps=False),
    "linear_frozen_ramp": lambda: RateModel("frozen", jumps=False, lanes=False),
    "linear_annual_no_ramp": lambda: RateModel("annual", ramp=False, jumps=False, lanes=False),
    "linear_annual_ramp": lambda: RateModel("annual", jumps=False, lanes=False),
    "hgb_no_calendar": lambda: Boosted(STATIC),
    "hgb_ramp": lambda: Boosted(STATIC + ["ramp"]),
    "hgb_day_ramp": lambda: Boosted(STATIC + ["day", "ramp"]),
    "catboost_ramp": lambda: Boosted(STATIC + ["ramp"], "catboost"),
    "catboost_day_ramp": lambda: Boosted(STATIC + ["day", "ramp"], "catboost"),
    "hybrid_linear_hgb": lambda: Boosted(STATIC, residual=True),
    # Ablations
    "ablation_linear_uncleaned": lambda: RateModel(clean=False),
    "ablation_hgb_ramp_uncleaned": lambda: Boosted(STATIC + ["ramp"], clean=False),
    "ablation_hgb_ramp_quote_signal": lambda: Boosted(STATIC + ["ramp", "quote_signal"]),
    "ablation_hgb_day_ramp_quote_signal":
        lambda: Boosted(STATIC + ["day", "ramp", "quote_signal"]),
}


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    return {
        "n": len(actual),
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error**2).mean()),
        "mape_pct": 100 * np.abs(error / actual).mean(),
        "r2": 1 - (error**2).sum() / ((actual - actual.mean()) ** 2).sum(),
        "bias": error.mean(),
        "bias_pct": 100 * error.sum() / actual.sum(),
    }


def score(name, data, X, y, train, test) -> dict:
    """Fit on `train`, score on `test`: all raw rows, and rows with credible labels.

    A test label counts as corrupted when it is more than exp(0.4) away from the
    reference RateModel fitted on `train`; the same mask is used for every model.
    """
    clean = np.abs(y[test] - RateModel().fit(X[train], y[train]).predict(X[test])) \
        < CORRUPT_LOG_RATIO
    clean = clean.to_numpy()
    predicted = np.exp(MODELS[name]().fit(X[train], y[train]).predict(X[test])) \
        * data.loc[test, "distance"].to_numpy()
    actual = data.loc[test, "posted_rate"].to_numpy()
    result = {"clean": metrics(actual[clean], predicted[clean]),
              "raw": metrics(actual, predicted)}
    # How much of the error is the daily price level: remove each day's median log error.
    log_error = pd.Series(np.log(predicted / actual)[clean])
    level = log_error.groupby(data.loc[test, "date"].to_numpy()[clean]).transform("median")
    result["clean_mae_day_level_removed"] = float(
        np.abs(predicted[clean] * np.exp(-level.to_numpy()) - actual[clean]).mean())
    month = data.loc[test, "date"].dt.month.to_numpy()
    result["clean_bias_pct_by_month"] = {
        int(m): metrics(actual[clean & (month == m)], predicted[clean & (month == m)])["bias_pct"]
        for m in np.unique(month)}
    return result


def split(month: pd.Series, last: int, test_months: tuple) -> tuple[pd.Series, pd.Series]:
    """Train on every month up to `last`; test on `test_months`."""
    return month <= last, month.isin(test_months)


def average(results: list[dict]) -> dict:
    mean = {part: {k: float(np.mean([r[part][k] for r in results]))
                   for k in results[0][part]} for part in ("clean", "raw")}
    key = "clean_mae_day_level_removed"
    return {**mean, key: float(np.mean([r[key] for r in results]))}


def main() -> None:
    data = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
    X, y = prepare(data), log_rpm(data)
    X["quote_signal"] = data["quote_signal"]  # only the two ablation models use this
    month = data["date"].dt.month
    dev = month <= HOLDOUT_FOLD[0]

    # Unseen-city test: hide 8 random cities from Jan-Jun, score Jul-Aug loads touching them.
    cities = np.array(sorted(set(data["pickup"]) | set(data["delivery"])))
    hidden = []
    for seed in range(8):
        chosen = np.random.default_rng(seed).choice(cities, 8, replace=False)
        touches = data["pickup"].isin(chosen) | data["delivery"].isin(chosen)
        hidden.append(((month <= 6) & ~touches, month.isin((7, 8)) & touches))
    known = [(a, month.isin((7, 8)) & ~b) for a, b in hidden]

    dev_index = np.flatnonzero(dev)
    random_folds = []
    for _, part in KFold(5, shuffle=True, random_state=SEED).split(dev_index):
        test = pd.Series(np.isin(np.arange(len(data)), dev_index[part]))
        random_folds.append((dev & ~test, test))

    forward = {f: split(month, *f) for f in ALL_FOLDS}  # shared objects, so each is scored once
    schemes = {
        "forward_dev": (list(MODELS), [forward[f] for f in DEV_FOLDS]),
        "random_kfold": (list(MODELS), random_folds),
        "hidden_cities": ([CHOSEN, "linear_trend_ramp", "linear_basic", "hgb_ramp",
                           "catboost_ramp", "hybrid_linear_hgb"], hidden),
        "hidden_cities_known_loads": ([CHOSEN, "linear_trend_ramp", "hgb_ramp"], known),
        "final_holdout": (list(MODELS), [forward[HOLDOUT_FOLD]]),
        "forward_all": (list(MODELS), list(forward.values())),
    }

    jobs = {(name, id(fold)): (name, fold) for names, folds in schemes.values()
            for name in names for fold in folds}
    scored = dict(zip(jobs, Parallel(JOBS)(
        delayed(score)(name, data, X, y, *fold) for name, fold in jobs.values())))

    report = {
        "chosen_model": CHOSEN,
        "first_choice": FIRST_CHOICE,
        "selection_history": (
            f"1. {FIRST_CHOICE} was fixed before scoring final_holdout, because January to August "
            "looked like a yearly cycle; it under-predicted there. 2. linear_trend_ramp was "
            "adopted after that result. 3. Lane effects and the market-jump term were added "
            f"after a review of all ten months, giving {CHOSEN}. No score for the final model "
            "is an untouched estimate."),
        "definitions": {
            "forward_dev": "mean of 4 folds: train Jan-M, test months M+1..M+2, M=Mar..Jun",
            "final_holdout": "train Jan-Aug, test Sep-Oct; not scored before first_choice was fixed, but "
                             "seen during data exploration",
            "forward_all": "forward_dev plus Jan-Jul -> Aug-Sep and Jan-Aug -> Sep-Oct",
            "random_kfold": "5-fold shuffled, Jan-Aug rows; optimistic, for contrast only",
            "hidden_cities": "8 random cities removed from Jan-Jun; Jul-Aug loads touching them",
            "hidden_cities_known_loads": "same fits, Jul-Aug loads not touching hidden cities",
            "clean": f"test rows with |log(actual/reference)| < {CORRUPT_LOG_RATIO}",
            "raw": "all test rows, corrupted labels included",
            "clean_mae_day_level_removed": "clean MAE after removing each day's median log error",
        },
    }
    for scheme, (names, splits) in schemes.items():
        report[scheme] = {}
        print(f"\n{scheme:34s}{'MAE':>8s}{'RMSE':>8s}{'MAPE%':>8s}{'R2':>8s}{'bias%':>8s}"
              f"{'rawMAE':>9s}{'rawRMSE':>9s}")
        for name in names:
            folds = [scored[name, id(fold)] for fold in splits]
            entry = {"mean": average(folds), "folds": folds}
            report[scheme][name] = entry
            c, r = entry["mean"]["clean"], entry["mean"]["raw"]
            print(f"{name:34s}{c['mae']:8.2f}{c['rmse']:8.2f}{c['mape_pct']:8.2f}{c['r2']:8.4f}"
                  f"{c['bias_pct']:8.2f}{r['mae']:9.2f}{r['rmse']:9.2f}")
    path = ROOT / "reports/metrics.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
