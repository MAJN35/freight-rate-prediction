"""Data audit for the freight-rate assessment.

Run from anywhere:  .venv/bin/python src/audit.py
Reads   data/train_test.csv, data/validation.csv  (never modified)
Writes  reports/audit.json, reports/figures/fig_{quote_signal,label_outliers,market_season}.png

"Expected rate" below is a deliberately simple out-of-fold additive model of log(rate per mile):
smooth log-distance + smooth weight + equipment + pickup + delivery + one level per calendar day.
It is an audit yardstick, not the forecasting model (a day level cannot be extrapolated).
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figures"
OUTLIER = 0.35  # |log(actual/expected)| above this = corrupted label; sits in the empty gap
RAMP = 28  # days; R2 peaks at 28 among 14-35 days
CV = KFold(5, shuffle=True, random_state=0)
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ---------- helpers ----------
def load(name):
    d = pd.read_csv(ROOT / "data" / name, parse_dates=["date"])
    d["month"] = d.date.dt.month
    d["day"] = d.date.dt.strftime("%Y-%m-%d")
    d["log_dist"] = np.log(d.distance)
    d["abs_w"] = d.weight.abs()
    d["w_model"] = d.abs_w.fillna(d.abs_w.median())
    return d


def rate_model(day=True):
    cats = ["equipment", "pickup", "delivery"] + (["day"] if day else [])
    return make_pipeline(
        make_column_transformer(
            (SplineTransformer(8, knots="quantile"), ["log_dist", "w_model"]),
            (OneHotEncoder(handle_unknown="ignore"), cats)),
        Ridge(1.0, solver="lsqr"))


def robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def spearman(a, b):
    return a.corr(b, method="spearman")


def haversine(d):
    la1, lo1, la2, lo2 = (np.radians(d[c]) for c in
                          ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


# ---------- expected rate and corrupted labels ----------
def expected_log_rpm(tr):
    """Out-of-fold expectation; second pass trains on clean rows only, but scores every row."""
    y = np.log(tr.rpm)
    clean = (y - cross_val_predict(rate_model(), tr, y, cv=CV)).abs() < OUTLIER
    pred = pd.Series(0.0, tr.index)
    for fit, hold in CV.split(tr):
        fit = fit[clean.values[fit]]
        pred.iloc[hold] = rate_model().fit(tr.iloc[fit], y.iloc[fit]).predict(tr.iloc[hold])
    return pred


def audit_labels(tr):
    r, bad = tr.resid, tr.outlier
    core, ratio = r[~bad], np.exp(r[bad])
    hi, lo = ratio[ratio > 1], ratio[ratio < 1]
    leaky_plus = tr.month.isin([1, 2, 3, 6, 9])
    b = tr[bad & leaky_plus]
    return dict(
        n_corrupted=int(bad.sum()), share=bad.mean(), n_high=len(hi), n_low=len(lo),
        high_factor_min_med_max=[hi.min(), hi.median(), hi.max()],
        low_factor_min_med_max=[lo.min(), lo.median(), lo.max()],
        core_sd=core.std(), core_robust_sd=robust_sd(core), core_max_abs=core.abs().max(),
        outlier_min_abs=r[bad].abs().min(),
        n_by_abs_threshold={str(k): int((r.abs() > k).sum()) for k in (.1, .15, .2, .35, .5, .7)},
        share_by_month=tr.groupby("month").outlier.mean().to_dict(),
        share_by_equipment=tr.groupby("equipment").outlier.mean().to_dict(),
        # In "+" leak months: does quote_signal follow the corrupted label or the clean rate?
        quote_minus_label_rpm_median_abs=(b.quote_signal - b.rpm).abs().median(),
        quote_minus_expected_rpm_median_abs=(b.quote_signal - np.exp(b.pred)).abs().median())


# ---------- quote_signal ----------
def audit_quote(tr, va):
    clean = tr[~tr.outlier]
    out = {"train_by_month": {}, "validation_by_month": {}}
    for m, g in clean.groupby("month"):
        diff, tot = g.quote_signal - g.rpm, g.quote_signal + g.rpm
        rho = spearman(g.rpm, g.quote_signal)
        out["train_by_month"][m] = dict(
            regime="rpm" if rho > .5 else "4.15-rpm" if rho < -.5 else "noise",
            spearman_rpm=rho, spearman_distance=spearman(g.distance, g.quote_signal),
            spearman_expected_rpm=spearman(g.pred, g.quote_signal),
            sd_q_minus_rpm=diff.std(), median_q_plus_rpm=tot.median(), sd_q_plus_rpm=tot.std())
    # Regime is constant inside a month? Weakest daily correlation, signed to the month's regime.
    daily = clean.groupby(["month", "day"])[["rpm", "quote_signal"]].apply(
        lambda g: spearman(g.rpm, g.quote_signal))
    out["train_daily_spearman_min_max"] = {
        m: [s.min(), s.max()] for m, s in daily.groupby("month")}
    # Validation has no labels: use expected rpm from a no-date model as the stand-in for rpm.
    model = rate_model(day=False).fit(clean, np.log(clean.rpm))
    va = va.assign(pred=model.predict(va))
    for m, g in va.groupby("month"):
        d = g.groupby("day")[["pred", "quote_signal"]].apply(
            lambda x: spearman(x.pred, x.quote_signal))
        out["validation_by_month"][m] = dict(
            spearman_expected_rpm=spearman(g.pred, g.quote_signal),
            spearman_distance=spearman(g.distance, g.quote_signal),
            daily_spearman_min_max=[d.min(), d.max()], sd_q=g.quote_signal.std())
    return out


# ---------- weight ----------
def audit_weight(tr, va):
    """Fit on clean, positive-weight rows; score negative rows under competing treatments."""
    c = tr[~tr.outlier]
    pos, neg, mis = c[c.weight > 0], c[c.weight < 0], c[c.weight.isna()]
    m = rate_model().fit(pos, np.log(pos.rpm))
    med = pos.weight.median()

    def rmse(d, w):
        return float(np.sqrt(np.mean((np.log(d.rpm) - m.predict(d.assign(w_model=w))) ** 2)))
    effect = m.predict(pos.iloc[:1].assign(w_model=45000.)) - m.predict(pos.iloc[:1].assign(w_model=15000.))
    return dict(
        negative={"train": int((tr.weight < 0).sum()), "validation": int((va.weight < 0).sum())},
        missing={"train": int(tr.weight.isna().sum()), "validation": int(va.weight.isna().sum())},
        at_cap_47500={"train": int((tr.abs_w == 47500).sum()), "validation": int((va.abs_w == 47500).sum())},
        at_floor_5000={"train": int((tr.abs_w == 5000).sum()), "validation": int((va.abs_w == 5000).sum())},
        log_rmse_positive_rows=rmse(pos, pos.weight), n_clean_negative=len(neg),
        log_rmse_negative_rows_abs=rmse(neg, neg.abs_w),
        log_rmse_negative_rows_median_filled=rmse(neg, med),
        log_rmse_negative_rows_shuffled_abs=rmse(neg, neg.abs_w.sample(frac=1, random_state=0).values),
        log_rmse_negative_rows_clipped_to_floor=rmse(neg, 5000.),
        log_rmse_missing_rows_median_filled=rmse(mis, med),
        rate_effect_45k_vs_15k_lb=float(np.exp(effect[0]) - 1))


# ---------- structure, geography, drift ----------
def audit_structure(tr, va):
    key = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    feats = key + ["market_index", "quote_signal"]
    out = {n: dict(rows=len(d), first=d.day.min(), last=d.day.max(), days=d.day.nunique(),
                   duplicate_load_id=int(d.load_id.duplicated().sum()),
                   duplicate_all_features=int(d.duplicated(feats).sum()),
                   duplicate_load_key=int(d.duplicated(key).sum()),
                   same_lane_day_equipment=int(d.duplicated(["pickup", "delivery", "date", "equipment"]).sum()),
                   missing_market_index=int(d.market_index.isna().sum()),
                   same_pickup_delivery=int((d.pickup == d.delivery).sum()))
           for n, d in (("train", tr), ("validation", va))}
    k = key[:-1]
    out["loads_shared_ignoring_date"] = len(tr[k].drop_duplicates().merge(va[k].drop_duplicates()))
    out["dirty_share"] = {n: dict(weight_missing=d.weight.isna().mean(), weight_negative=(d.weight < 0).mean(),
                                  market_index_missing=d.market_index.isna().mean())
                          for n, d in (("train", tr), ("validation", va))}
    return out


def audit_geography(tr, va):
    known = set(tr.pickup) | set(tr.delivery)
    new = sorted((set(va.pickup) | set(va.delivery)) - known)
    p, q = va.pickup.isin(new), va.delivery.isin(new)
    lanes = set(tr.pickup + ">" + tr.delivery)
    both = pd.concat([tr, va], ignore_index=True)
    ends = pd.concat([both[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                      for s in ("pickup", "delivery")]).drop_duplicates()
    ratio = both.distance / haversine(both)
    lane = both.assign(ratio=ratio).groupby(["pickup", "delivery"])
    top = both.assign(ratio=ratio, hav=haversine(both)).drop_duplicates(["pickup", "delivery"]).nlargest(6, "ratio")
    cv = lane.distance.std() / lane.distance.mean()
    return dict(
        new_cities=new, loads_new_pickup=int(p.sum()), loads_new_delivery=int(q.sum()),
        loads_any_new=int((p | q).sum()), loads_both_new=int((p & q).sum()),
        any_new_by_month=(p | q).groupby(va.month).sum().to_dict(),
        loads_on_unseen_lane=int((~(va.pickup + ">" + va.delivery).isin(lanes)).sum()),
        coordinate_versions_per_city_max=int(ends.city.value_counts().max()),
        coordinates_on_clip_bound={c: int((ends[c].isin([b])).sum())
                                   for c, b in (("lon", -69.5), ("lat", 25.5))},
        distance_floor_70={"train": int((tr.distance == 70).sum()), "validation": int((va.distance == 70).sum())},
        ratio_quantiles={str(x): ratio.quantile(x) for x in (0, .01, .05, .5, .95, .99, .999, 1)},
        ratio_max_excluding_floor=ratio[both.distance > 70].max(),
        n_ratio_above_1_6=int((ratio > 1.6).sum()),
        most_extreme_lanes=[dict(lane=f"{r.pickup}>{r.delivery}", distance=r.distance, haversine=r.hav, ratio=r.ratio)
                            for r in top.itertuples()],
        median_within_lane_distance_cv=cv.median())


def audit_drift(tr, va):
    num = ["distance", "abs_w", "market_index", "quote_signal"]
    out = {"numeric": {c: dict(train_median=tr[c].median(), validation_median=va[c].median(),
                               ks=ks_2samp(tr[c].dropna(), va[c].dropna()).statistic) for c in num},
           "equipment_share": {n: d.equipment.value_counts(normalize=True).to_dict()
                               for n, d in (("train", tr), ("validation", va))}}
    both = pd.concat([tr, va], ignore_index=True)
    label = np.r_[np.zeros(len(tr)), np.ones(len(va))]
    X = both[["distance", "abs_w", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
    X["equipment"] = both.equipment.astype("category")
    known = (both.pickup.isin(tr.pickup) & both.delivery.isin(tr.delivery)).values

    def auc(X, y):
        clf = HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, early_stopping=False, categorical_features="from_dtype", random_state=0)
        p = cross_val_predict(clf, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), method="predict_proba")
        return roc_auc_score(y, p[:, 1])
    out["train_vs_validation_auc"] = dict(
        all_features=auc(X, label), without_market_index=auc(X.drop(columns="market_index"), label),
        without_market_index_known_cities=auc(X[known].drop(columns="market_index"), label[known]))
    return out


def audit_market(tr):
    """Mix-adjusted daily level: day coefficient of the audit model, then how market explains it."""
    c = tr[~tr.outlier]
    m = rate_model().fit(c, np.log(c.rpm))
    names = m[0].get_feature_names_out()
    coef = pd.Series(m[1].coef_, names).filter(like="day_")
    level = coef.set_axis(pd.to_datetime(coef.index.str.split("day_").str[-1]))
    mi = tr.groupby("date").market_index.median().reindex(level.index)
    X = pd.DataFrame({"mi": mi, "trend": (level.index - level.index[0]).days / 30.4})
    r2 = {n: LinearRegression().fit(X[cols], level).score(X[cols], level)
          for n, cols in (("market_index", ["mi"]), ("market_index_plus_trend", ["mi", "trend"]))}
    # Quarter-end ramp: 0 until RAMP days before the quarter closes, rising to 1 on the last day.
    to_end = (level.index.to_period("Q").end_time.normalize() - level.index).days.to_numpy()
    ramp = np.clip(1 - to_end / RAMP, 0, None)
    X["ramp"] = ramp
    full = LinearRegression().fit(X, level)
    r2["market_index_plus_trend_plus_quarter_end_ramp"] = full.score(X, level)
    b, left = full.coef_, level - full.predict(X)
    by_q = pd.DataFrame({f"ramp_{MONTHS[k-1]}": ramp * (level.index.month == k) for k in (3, 6, 9)}, index=level.index)
    Xq = pd.concat([X[["mi", "trend"]], by_q], axis=1)
    per_quarter = dict(zip(by_q, LinearRegression().fit(Xq, level).coef_[2:]))
    # Does a load's own market_index say more than its day's median? (same-day deviations only)
    dev = c.market_index - c.date.map(mi)
    ok = dev.notna()
    step = mi.rolling(7).mean()
    step = (step.shift(-6) - step.shift(1)).dropna()  # 7 days from each date against the 7 before
    return dict(r2_daily_level=r2, elasticity_per_1_market_index=b[0], trend_log_per_month=b[1],
                quarter_end_ramp_days=RAMP, quarter_end_ramp_log=b[2], quarter_end_ramp_log_by_quarter=per_quarter,
                residual_sd_daily_level=left.std(),
                load_level_market_index_slope=np.polyfit(dev[ok], c.resid[ok], 1)[0],
                largest_weekly_market_index_moves={d.strftime("%Y-%m-%d"): step[d] for d in
                                                   (step["2025-04"].idxmax(), step["2025-07"].idxmin(), step["2025-09":].idxmax())},
                mix_adjusted_level_by_month=(level - level.mean()).groupby(level.index.month).mean().to_dict(),
                market_index_median_by_month=tr.groupby("month").market_index.median().to_dict(),
                residual_level_by_weekday=left.groupby(left.index.dayofweek).mean().to_dict(),
                within_day_market_index_sd=(tr.market_index - tr.date.map(mi)).std())


# ---------- figures ----------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)


def title(fig, head, sub):
    fig.text(.012, .985, head, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(.012, .925, sub, fontsize=10.5, color=MUTED, va="top")


def fig_quote(tr, quote):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.4), sharex=True, sharey=True)
    clean = tr[~tr.outlier]
    for m, ax in zip(range(1, 11), axes.flat):
        g = clean[clean.month == m].sample(1200, random_state=0)
        q = quote["train_by_month"][m]
        color = {"rpm": BLUE, "4.15-rpm": ORANGE, "noise": "#8a8a8a"}[q["regime"]]
        ax.scatter(g.rpm, g.quote_signal, s=5, color=color, alpha=.35, lw=0, rasterized=True)
        what = {"rpm": "copies rate", "4.15-rpm": "mirrors rate", "noise": "noise"}[q["regime"]]
        ax.set_title(f"{MONTHS[m-1]}: {what}\nρ = {q['spearman_rpm']:+.3f}".replace("-", "−"), fontsize=9.5, color=INK)
        ax.set(xlim=(1.3, 4), ylim=(.4, 4))
        style(ax)
    fig.supxlabel("Posted rate per mile ($)", fontsize=10.5, color=INK, y=.02)
    fig.supylabel("quote_signal", fontsize=10.5, color=INK, x=.012)
    v = quote["validation_by_month"]
    title(fig, "quote_signal leaks the target, and its sign flips from month to month",
          f"Random 1,200 clean loads per month. In validation it is unrelated to expected rate "
          f"(ρ = {v[11]['spearman_expected_rpm']:+.2f} Nov, {v[12]['spearman_expected_rpm']:+.2f} Dec).".replace("-", "−"))
    fig.subplots_adjust(left=.07, right=.99, top=.8, bottom=.11, wspace=.1, hspace=.38)
    fig.savefig(FIGS / "fig_quote_signal.png", dpi=150)
    plt.close(fig)


def fig_outliers(tr, lab):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bins = np.linspace(-2, 2, 161)
    ax.hist(tr.resid[~tr.outlier], bins, color=BLUE)
    ax.hist(tr.resid[tr.outlier], bins, color=ORANGE)
    ax.set_yscale("log")
    ticks = [.2, .33, .5, 1, 2, 3, 5]
    ax.set_xticks(np.log(ticks), [f"{t:g}×" for t in ticks])
    ax.set(xlim=(-2, 2), ylim=(.7, 6e4))
    ax.set_xlabel("Actual rate ÷ expected rate (log scale)", fontsize=10.5, color=INK)
    ax.set_ylabel("Loads per bin (log scale)", fontsize=10.5, color=INK)
    style(ax)
    lo, hi = lab["low_factor_min_med_max"], lab["high_factor_min_med_max"]
    for x, n, f in ((np.log(lo[1]), lab["n_low"], lo), (np.log(hi[1]), lab["n_high"], hi)):
        ax.text(x, 150, f"{n} loads\n{f[0]:.2f}× to {f[2]:.2f}×", ha="center", color=INK, fontsize=10.5)
    ax.text(.14, 9000, f"{(~tr.outlier).sum():,} clean loads\nspread (sd) {lab['core_sd']:.1%}", color=INK, fontsize=10.5)
    title(fig, f"{lab['share']:.1%} of posted rates are corrupted, and cleanly separable",
          "Posted rate against an out-of-fold expectation from distance, weight, equipment, cities and day.")
    fig.subplots_adjust(left=.09, right=.98, top=.83, bottom=.13)
    fig.savefig(FIGS / "fig_label_outliers.png", dpi=150)
    plt.close(fig)


def fig_market(tr, va):
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    rpm = tr[~tr.outlier].groupby("date").rpm.median()
    mt, mv = (d.groupby("date").market_index.median() for d in (tr, va))
    for ax, series, color in ((a, rpm, BLUE), (b, mt, BLUE), (b, mv, ORANGE)):
        ax.plot(series, color=color, lw=.8, alpha=.35)
        ax.plot(series.rolling(7, center=True).mean(), color=color, lw=2)
    for ax, name in ((a, "Median rate per mile ($)"), (b, "Median market_index")):
        ax.axvspan(va.date.min(), va.date.max(), color="#f3f3f3", zorder=0)
        ax.set_title(name, loc="left", fontsize=10.5, color=INK)
        style(ax)
    for q in ("2025-03-31", "2025-06-30", "2025-09-30"):
        a.axvline(pd.Timestamp(q), color="#999999", lw=1, ls=(0, (3, 3)))
        a.text(mdates.date2num(pd.Timestamp(q)) - 2, 2.4, "quarter end", ha="right", color=MUTED, fontsize=9.5, va="center")
    a.set_ylim(1.94, 2.43)
    a.text(pd.Timestamp("2025-12-01"), rpm.mean(), "validation:\nrates to predict", ha="center", va="center", color=MUTED, fontsize=10.5)
    b.text(pd.Timestamp("2025-12-01"), 1.06, "validation", ha="center", color=INK, fontsize=10.5)
    b.text(pd.Timestamp("2025-02-10"), 1.12, "train", ha="center", color=INK, fontsize=10.5)
    b.xaxis.set_major_locator(mdates.MonthLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    b.set_xlim(tr.date.min(), va.date.max())
    title(fig, "Rates climb into each quarter end, a move market_index does not show",
          "Daily medians, 2025 (thin) with 7-day average (thick). Corrupted labels removed.")
    fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.06, hspace=.22)
    fig.savefig(FIGS / "fig_market_season.png", dpi=150)
    plt.close(fig)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return round(float(o), 5) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    tr, va = load("train_test.csv"), load("validation.csv")
    tr["rpm"] = tr.posted_rate / tr.distance
    tr["pred"] = expected_log_rpm(tr)
    tr["resid"] = np.log(tr.rpm) - tr.pred
    tr["outlier"] = tr.resid.abs() > OUTLIER
    res = dict(structure=audit_structure(tr, va), labels=audit_labels(tr), quote_signal=audit_quote(tr, va),
               weight=audit_weight(tr, va), geography=audit_geography(tr, va), drift=audit_drift(tr, va),
               market=audit_market(tr))
    fig_quote(tr, res["quote_signal"])
    fig_outliers(tr, res["labels"])
    fig_market(tr, va)
    text = json.dumps(jsonable(res), indent=1)
    (ROOT / "reports" / "audit.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
