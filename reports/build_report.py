"""Build reports/report.docx and reports/report.pdf.

    python reports/build_report.py      (needs python-docx and LibreOffice)

Scores come from metrics.json and audit.json. The December breakdown and the ramp-length
scan are recomputed from the code in src/, so rerun this after train.py, predict.py and score.py.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import EQUIPMENT, RateModel, daily_market, jump_level, log_rpm, prepare  # noqa: E402
from scan_params import dev_mae  # noqa: E402

METRICS = json.loads((ROOT / "reports/metrics.json").read_text())
AUDIT = json.loads((ROOT / "reports/audit.json").read_text())
FINAL, FIRST, SECOND = METRICS["chosen_model"], METRICS["first_choice"], "linear_trend_ramp"
WIDTH = 7.0  # text width in inches
DARK = RGBColor(0x06, 0x4A, 0x56)


def get(scheme, model, field="mae", part="clean"):
    return METRICS[scheme][model]["mean"][part][field]


def usd(value):
    return f"${value:,.2f}"


def pct(value, digits=1):
    return f"{value:+.{digits}f}%".replace("-", "−")


# ---------------------------------------------------------------- December facts
def december_facts() -> dict:
    train = pd.read_csv(ROOT / "data/train_test.csv")
    validation = pd.read_csv(ROOT / "data/validation.csv")
    all_market = daily_market(pd.concat([train, validation]))
    model = RateModel().fit(prepare(train, all_market), log_rpm(train))
    chart = pd.read_csv(ROOT / "data/december_chart_inputs.csv", parse_dates=["date"])
    rate, market = chart["predicted_rate"], daily_market(validation)
    # Ramp by equipment, trend and market effect, read from the model by moving one input at a time.
    row = prepare(train.head(1).assign(equipment="Dry Van", distance=360), all_market)
    base = model.predict(row)[0]
    ramp = {}
    for kind in EQUIPMENT:
        load = row.assign(equipment=kind)
        rise = model.predict(load.assign(ramp=1.0))[0] - model.predict(load.assign(ramp=0.0))[0]
        ramp[kind] = 100 * np.expm1(rise)
    trend = model.predict(row.assign(day=row["day"] + 30))[0] - base
    level = lambda m: model.predict(row.assign(market=m))[0]  # noqa: E731
    first, last = market[chart["date"].iloc[0]], market[chart["date"].iloc[-1]]
    return {
        "first": rate.iloc[0], "last": rate.iloc[-1],
        "rise": 100 * (rate.iloc[-1] / rate.iloc[0] - 1),
        "ramp": ramp, "trend": 100 * np.expm1(trend),
        "market_first": first, "market_last": last,
        "market_effect": 100 * np.expm1(level(last) - level(first)),
        "dropped": int((~model.kept_).sum()),
        "jumps": jump_level(all_market).diff().loc[lambda d: d.abs() > 0],
    }


# ---------------------------------------------------------------- docx helpers
doc = Document()


def setup():
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(0.75)
    section.top_margin = section.bottom_margin = Inches(0.7)
    doc.core_properties.author = "Mohammadali Javadinasab"
    doc.core_properties.comments = ""
    doc.core_properties.title = "Freight rate prediction: report"
    for name, size, before, after in [("Normal", 10, 0, 6), ("Title", 20, 0, 6),
                                      ("Heading 1", 13, 12, 4), ("Caption", 8.5, 2, 8),
                                      ("List Bullet", 10, 0, 3)]:
        style = doc.styles[name]
        style.font.name, style.font.size = "Arial", Pt(size)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        for theme in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{theme}"), None)
        fonts.set(qn("w:eastAsia"), "Arial")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        spacing = style.element.pPr.find(qn("w:contextualSpacing"))
        if spacing is not None:
            style.element.pPr.remove(spacing)
        if name in ("Title", "Heading 1"):
            style.font.color.rgb, style.font.bold = DARK, True
            style.paragraph_format.keep_with_next = True
    doc.styles["Normal"].paragraph_format.line_spacing = 1.08
    caption = doc.styles["Caption"].font
    caption.bold, caption.italic, caption.color.rgb = False, False, RGBColor(0x55, 0x55, 0x55)
    border = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if border is not None:
        doc.styles["Title"].element.pPr.remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for kind, text in [("begin", None), (None, "PAGE"), ("end", None)]:
        run = footer.add_run()
        run.font.size = Pt(8)
        if kind:
            item = OxmlElement("w:fldChar")
            item.set(qn("w:fldCharType"), kind)
        else:
            item = OxmlElement("w:instrText")
            item.text = text
        run._r.append(item)


def write(paragraph, text, size=None):
    """Add text to a paragraph; **double stars** mark bold."""
    for i, piece in enumerate(text.split("**")):
        run = paragraph.add_run(piece)
        run.bold = True if i % 2 else None
        if size:
            run.font.size = Pt(size)
    return paragraph


def para(text, style=None, keep=False):
    p = write(doc.add_paragraph(style=style), text)
    p.paragraph_format.keep_with_next = keep
    return p


def heading(text):
    doc.add_heading(text, 1)


def table(rows, widths, numeric_from=99, bold_row=None, size=8.5):
    t = doc.add_table(len(rows), len(rows[0]), style="Table Grid")
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        line = OxmlElement(f"w:{edge}")
        visible = edge in ("top", "bottom", "insideH")
        line.set(qn("w:val"), "single" if visible else "nil")
        line.set(qn("w:sz"), "4")
        line.set(qn("w:color"), "BFCBCE")
        borders.append(line)
    t._tbl.tblPr.append(borders)
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for r, row in enumerate(rows):
        props = t.rows[r]._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if r == 0:
            props.append(OxmlElement("w:tblHeader"))
        for c, text in enumerate(row):
            cell = t.cell(r, c)
            cell.width = Inches(widths[c])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            # Header stays with the first row; short numeric tables stay on one page.
            p.paragraph_format.keep_with_next = r == 0 or (numeric_from < 99 and r < len(rows) - 1)
            if c >= numeric_from:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            write(p, f"**{text}**" if r in (0, bold_row) else text, size)
            if r in (0, bold_row):
                shade = OxmlElement("w:shd")
                shade.set(qn("w:val"), "clear")
                shade.set(qn("w:fill"), "E3ECEE" if r == 0 else "F3F7F8")
                cell._tc.get_or_add_tcPr().append(shade)


def figure(path, caption, alt, width=WIDTH):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    picture = p.add_run().add_picture(str(ROOT / path), width=Inches(width))
    picture._inline.docPr.set("descr", alt)
    doc.add_paragraph(caption, style="Caption")


# ---------------------------------------------------------------- content
def build():
    setup()
    labelled = pd.read_csv(ROOT / "data/train_test.csv")
    scan = {days: dev_mae(labelled, ramp_days=days) for days in (14, 21, 28, 35, 42)}
    with_quote, without = ([f["clean"]["mae"] for f in METRICS["forward_dev"][m]["folds"]] for m in
                           ("ablation_hgb_day_ramp_quote_signal", "hgb_day_ramp"))
    monthly = [b for f in METRICS["forward_all"][FINAL]["folds"]
               for b in f["clean_bias_pct_by_month"].values()]
    dec = december_facts()
    labels, weight, geo = AUDIT["labels"], AUDIT["weight"], AUDIT["geography"]
    market, structure = AUDIT["market"], AUDIT["structure"]
    assert dec["dropped"] == labels["n_corrupted"]
    jumps = ", ".join(f"{d.day} {d:%B} ({v:+.2f})".replace("-", "−") for d, v in dec["jumps"].items())
    level = lambda m, scheme="forward_dev": METRICS[scheme][m]["mean"]["clean_mae_day_level_removed"]  # noqa: E731
    missing = {k: structure[k]["missing_market_index"] for k in ("train", "validation")}
    by_month = METRICS["final_holdout"][FIRST]["folds"][0]["clean_bias_pct_by_month"]
    r2 = market["r2_daily_level"]

    doc.add_paragraph("Freight rate prediction: report", style="Title")
    doc.add_paragraph("Mohammadali Javadinasab")

    heading("Summary")
    para(
        f"I predict log rate per mile with a ridge regression: smooth terms for distance, weight "
        f"and location, plus market_index, a linear time trend, a rise into each quarter end, a term "
        f"for sudden market jumps and a small correction for each lane. "
        f"Trained on past months and tested on the next two, it has a mean absolute error (MAE) of "
        f"**{usd(get('forward_dev', FINAL))}** ({get('forward_dev', FINAL, 'mape_pct'):.1f}% of the "
        f"rate) on loads with credible labels. On all loads, including the corrupted labels "
        f"described below, it is **{usd(get('forward_dev', FINAL, part='raw'))}**.")
    para(
        f"**No score for the final model is untouched.** My first choice, an annual cycle, failed the "
        f"Sep–Oct holdout: MAE {usd(get('final_holdout', FIRST))}, with predictions "
        f"{abs(get('final_holdout', FIRST, 'bias_pct')):.1f}% too low. I switched to a linear trend, which "
        f"scores {usd(get('final_holdout', SECOND))} on the same months. After a review I added a small "
        f"correction for each lane and a term for sudden jumps in market_index, which brings Sep–Oct to "
        f"{usd(get('final_holdout', FINAL))}. I had seen all ten months by then.")

    heading("1. What I found in the data")
    para(
        f"The development file has {structure['train']['rows']:,} loads from January to October 2025. "
        f"The validation file has {structure['validation']['rows']:,} from November and December, so "
        f"the task is a forecast. The issues that changed the solution:", keep=True)
    para("Table 1. Data issues and what I did about them.", "Caption", keep=True)
    table([
        ["Issue", "Evidence", "Treatment"],
        ["quote_signal leaks the target",
         "Equals rate per mile plus small noise in Jan, Feb, Mar, Jun and Sep. Equals 4.15 minus "
         "rate per mile in Apr, May, Jul and Oct. Noise in Aug and, judged against expected rates, "
         "apparently in Nov–Dec too.",
         "Dropped."],
        ["Corrupted labels",
         f"{labels['n_corrupted']} loads ({100 * labels['share']:.1f}%) are "
         f"{labels['high_factor_min_med_max'][0]:.1f}–{labels['high_factor_min_med_max'][2]:.1f}× or "
         f"{labels['low_factor_min_med_max'][0]:.2f}–{labels['low_factor_min_med_max'][2]:.2f}× the "
         f"expected rate. No load falls between "
         f"{100 * labels['core_max_abs']:.0f}% and {100 * labels['outlier_min_abs']:.0f}% log error.",
         "Removed in training, using training rows only. Scores shown with and without them."],
        ["Negative weight",
         f"{weight['negative']['train']} development and {weight['negative']['validation']} validation "
         f"loads. With the sign removed they fit as well as ordinary loads.",
         "Absolute value."],
        ["Missing weight",
         f"{weight['missing']['train']} development and {weight['missing']['validation']} validation loads.",
         "Training median. Error on these loads is higher "
         f"(log RMSE {weight['log_rmse_missing_rows_median_filled']:.3f} against "
         f"{weight['log_rmse_positive_rows']:.3f})."],
        ["Missing market_index",
         f"{missing['train']} development and {missing['validation']} validation loads. The index "
         f"varies little within a day.",
         "Same-day median."],
        ["Unseen cities",
         f"{len(geo['new_cities'])} cities appear only in validation, on {geo['loads_any_new']:,} "
         f"loads ({100 * geo['loads_any_new'] / structure['validation']['rows']:.1f}%).",
         "Location enters as a smooth surface over coordinates, not as city names."],
        ["City coordinates",
         "One location per city, but some are hundreds of miles from the real place. The file’s "
         "distances agree with its coordinates.",
         "Used as given, for relative position only."],
        ["Quarter-end rise",
         f"Rates climb about {100 * market['quarter_end_ramp_log']:.0f}% over the last "
         f"{market['quarter_end_ramp_days']} days of a quarter, then drop back. market_index plus "
         f"trend explains {100 * r2['market_index_plus_trend']:.0f}% of daily movement; adding the "
         f"rise explains {100 * r2['market_index_plus_trend_plus_quarter_end_ramp']:.0f}%.",
         "Ramp feature from 0 to 1, with its own size for each equipment type."],
        ["Lane effects",
         f"Some pickup–delivery pairs are consistently dearer or cheaper than the model expects. "
         f"Correcting for this cuts development MAE from {usd(get('forward_dev', SECOND))} to "
         f"{usd(get('forward_dev', 'trend_lanes'))}.",
         "Average training error per lane, shrunk towards zero. Unseen lanes get no correction."],
        ["Market jumps",
         f"market_index jumps on {jumps}. Rates move further at a jump than the usual index slope "
         f"predicts.",
         "One extra term: the running total of jump sizes. A jump is a change of more than 0.1 in the "
         "7-day mean of market_index; any threshold from 0.03 to 0.11 finds the same three."],
    ], [1.25, 3.75, 2.0])
    p = para(
        f"quote_signal is the trap in this dataset. Adding it to a boosted-tree model cuts random-split "
        f"MAE from {usd(get('random_kfold', 'hgb_day_ramp'))} to "
        f"{usd(get('random_kfold', 'ablation_hgb_day_ramp_quote_signal'))}, but raises "
        f"forward-in-time MAE from {usd(get('forward_dev', 'hgb_day_ramp'))} to "
        f"{usd(get('forward_dev', 'ablation_hgb_day_ramp_quote_signal'))}, because the relationship "
        f"learned in one month reverses in another. The April–May fold, where the sign first flips, "
        f"drives that mean ({usd(without[0])} to {usd(with_quote[0])}). The other three folds go from "
        f"${min(without[1:]):.1f}–{max(without[1:]):.1f} to "
        f"${min(with_quote[1:]):.1f}–{max(with_quote[1:]):.1f}.")
    p.paragraph_format.space_before = Pt(8)

    heading("2. Validation approach and split")
    para(
        "I used forward-chaining, expanding windows: train on every month up to a cut-off, test on "
        "the next two months, then move the cut-off forward. This copies the real task, which trains "
        "on January–October and predicts the following two months. I kept September–October out of the "
        "four development folds as a final holdout.")
    para(
        "I did not use a random split to choose the model. It puts loads from the same days on both "
        "sides, so the model only fills gaps between known days and never has to predict a future "
        "price level. It also rewards quote_signal, whose meaning changes by month (Figure 1).")
    figure("reports/figures/fig_quote_signal.png",
           "Figure 1. quote_signal against posted rate per mile, by month (ρ is rank correlation).",
           "Ten monthly scatter plots: quote_signal copies the rate in five months, mirrors it in "
           "four and is noise in August.", 5.3)
    folds = [("Jan–Mar", "Apr–May"), ("Jan–Apr", "May–Jun"), ("Jan–May", "Jun–Jul"), ("Jan–Jun", "Jul–Aug")]
    bad = 100 * (1 - get("forward_dev", FINAL, "n") / get("forward_dev", FINAL, "n", "raw"))
    rows = [["Fold", "Train", "Test", "First: annual cycle", "Second: trend", "Final: trend, jumps, lanes"]]
    for i, (a, b) in enumerate(folds):
        rows.append([f"Development {i + 1}", a, b] + [
            usd(METRICS["forward_dev"][m]["folds"][i]["clean"]["mae"]) for m in (FIRST, SECOND, FINAL)])
    rows.append(["Development mean", "–", "–"] + [usd(get("forward_dev", m)) for m in (FIRST, SECOND, FINAL)])
    rows.append(["Holdout", "Jan–Aug", "Sep–Oct", usd(get("final_holdout", FIRST))]
                + [usd(get("final_holdout", m)) + " (post-hoc)" for m in (SECOND, FINAL)])
    para("Table 2. MAE on clean rows, by fold. All three models include the quarter-end rise.",
         "Caption", keep=True)
    table(rows, [1.4, 0.8, 0.8, 1.2, 1.35, 1.45], numeric_from=3)
    p = para(
        f"**Clean and raw scores.** A test row is “clean” when its posted rate is within a factor of "
        f"about 1.5 (0.4 in log terms) of a reference model fitted only on that fold’s training rows. "
        f"The same rows are used for every model. “Raw” means every test row. The final model’s "
        f"development MAE is {usd(get('forward_dev', FINAL))} clean and "
        f"{usd(get('forward_dev', FINAL, part='raw'))} raw. The gap comes from about {bad:.1f}% of rows whose "
        f"labels are wrong by a factor of two or more. If the hidden validation labels are corrupted "
        f"in the same way, expect a score near the raw figure.")
    p.paragraph_format.space_before = Pt(8)
    para(
        f"**Unseen cities.** I also hid eight random cities from training, eight times over, and scored "
        f"July–August loads touching them. Clean MAE was {usd(get('hidden_cities', FINAL))}, against "
        f"{usd(get('hidden_cities_known_loads', FINAL))} for the other loads in the same months. "
        f"Lane corrections do not help unseen cities; the smooth location surface does that work.")

    heading("3. Model choice")
    para(
        "Rate effects multiply, so on the log scale they add, and a linear model with smooth terms fits "
        "them well. I compared it with a median lookup table and tree boosting on the same splits (Table 3).")
    para(
        f"**Why I changed the model.** I started with an annual cycle because January to August looked "
        f"like a yearly cycle, and I fixed that choice before scoring September–October. A flat level "
        f"scored slightly better on the development folds ({usd(get('forward_dev', 'linear_frozen_ramp'))} "
        f"against {usd(get('forward_dev', FIRST))}), and the trend slightly worse "
        f"({usd(get('forward_dev', SECOND))}). The annual cycle then under-predicted September by "
        f"{abs(by_month['9']):.1f}% and October by {abs(by_month['10']):.1f}%, so I switched to the trend. "
        f"With lanes and jumps added, the trend also leads on the development folds: "
        f"{usd(get('forward_dev', FINAL))}, against {usd(get('forward_dev', 'flat_lanes'))} for the best "
        f"flat-level version and {usd(get('forward_dev', 'annual_lanes'))} for the best annual version (both "
        f"with lanes but no jump term). Without the jump term the flat level leads. That comparison is "
        f"post-hoc too, and most of the jump term’s gain comes from the fold containing the July jump.")
    names = [
        ("median_baseline", "Median by equipment and distance"),
        ("linear_no_calendar", "Linear, no calendar terms"),
        (FIRST, "Linear, annual cycle + ramp (first choice)"),
        ("linear_frozen_ramp", "Linear, last level held flat + ramp"),
        (SECOND, "Linear, trend + ramp (second choice)"),
        ("trend_lanes", "  + lanes only"),
        ("trend_jumps", "  + jumps only"),
        (FINAL, "  + lanes and jumps (final)"),
        ("hybrid_linear_hgb", "Final model + boosting on residuals"),
        ("hgb_day_ramp", "HistGradientBoosting, day + ramp"),
        ("catboost_day_ramp", "CatBoost, day + ramp"),
    ]
    rows = [["Model", "Random split, clean", "Dev folds, clean", "Dev folds, raw",
             "Sep–Oct, clean", "Sep–Oct bias"]]
    rows += [[label, usd(get("random_kfold", m)), usd(get("forward_dev", m)),
              usd(get("forward_dev", m, part="raw")), usd(get("final_holdout", m)),
              pct(get("final_holdout", m, "bias_pct"))] for m, label in names]
    para("Table 3. MAE by model. Only the first choice was fixed before Sep–Oct was scored; other Sep–Oct figures are post-hoc.",
         "Caption", keep=True)
    table(rows, [2.6, 0.95, 0.85, 0.85, 0.9, 0.85], numeric_from=1,
          bold_row=1 + [m for m, _ in names].index(FINAL))
    p = para(
        f"**Ramp length.** I set it on the development folds. MAE is {usd(scan[14])} at 14 days, "
        f"{usd(scan[21])} at 21, {usd(scan[28])} at 28, {usd(scan[35])} at 35 and {usd(scan[42])} at "
        f"42, so 28 days is the best of these.")
    p.paragraph_format.space_before = Pt(8)
    para(
        f"**Why not boosting.** CatBoost was close on a random split "
        f"({usd(get('random_kfold', 'catboost_day_ramp'))} against {usd(get('random_kfold', FINAL))}) but "
        f"much worse on future months ({usd(get('forward_dev', 'catboost_day_ramp'))} against "
        f"{usd(get('forward_dev', FINAL))}). Giving it the jump term as well only brings it to "
        f"{usd(get('forward_dev', 'catboost_day_ramp_jump'))}. Most of the gap is error in the daily price "
        f"level: with each day’s median error removed, the two are {usd(level('catboost_day_ramp'))} and "
        f"{usd(level(FINAL))}. I used fixed settings, so tuning might narrow the gap. Boosting the final "
        f"model’s residuals did not help ({usd(get('forward_dev', 'hybrid_linear_hgb'))}).")

    heading("4. December prediction chart")
    figure("scorer_results/candidate_december.png",
           "Figure 2. Fixed December chart, produced by the provided score.py and not edited.",
           "Line chart of the daily predicted rate for a fixed Lexington to Fort Wayne load in "
           "December 2025, with a weekly wave and a rising level.")
    para(
        f"Only the date changes, so the line moves through three terms: market_index, the quarter-end rise and the trend. The prediction goes "
        f"from {usd(dec['first'])} on December 1 to {usd(dec['last'])} on December 31 "
        f"({pct(dec['rise'])}). The vertical axis does not start at zero, so the moves look larger than "
        f"they are.", keep=True)
    para(f"**Weekly wave:** market_index rises and falls every seven days; the model has no weekday "
         f"feature. The chart file has no market_index, so I use the same-day median from the inputs in "
         f"validation.csv. The index goes "
         f"from {dec['market_first']:.2f} on the 1st to {dec['market_last']:.2f} on the 31st, which "
         f"adds about {dec['market_effect']:.1f}% between those two days.", "List Bullet")
    para(f"**Quarter-end rise:** starts after December 3 and reaches {dec['ramp']['Dry Van']:.1f}% on December 31 "
         f"for Dry Van. The fitted rise is larger for Reefer ({dec['ramp']['Reefer']:.1f}%) and Flatbed "
         f"({dec['ramp']['Flatbed']:.1f}%), which is why the average in Table 1 is higher. This assumes December behaves like March, June and September (Figure 3).", "List Bullet")
    para(f"**Trend:** about {dec['trend']:.1f}% over the month.", "List Bullet")
    para("The local peak on December 25 is the weekly wave, not a holiday effect.")

    figure("reports/figures/fig_market_season.png",
           "Figure 3. Daily rate per mile and market_index. The quarter-end rises are in the rates but "
           "not in the index.",
           "Two line charts by day: rate per mile peaks at the end of March, June and September; "
           "market_index steps up in April, down in July and up in October.", 4.6)

    heading("5. Limitations")
    for text in [
        "**No untouched score for the final model.** I chose its terms after seeing all ten months, "
        "and my first data exploration had already covered them, including the quarter-end pattern. "
        "The development scores are therefore somewhat optimistic too.",
        f"**If the January–October patterns continue, the Nov–Dec level could still be off by about 1%.** "
        f"If they do not, it could be worse: my first model missed Sep–Oct by "
        f"{abs(get('final_holdout', FIRST, 'bias_pct')):.1f}%. Tested one or two months ahead, the "
        f"final model’s clean bias in a single month ranged from {pct(min(monthly), 2)} to "
        f"{pct(max(monthly), 2)}, but its terms were chosen after seeing those months.",
        "**The jump effect rests on three jumps,** and dating a jump uses up to six later days of "
        "market_index. In live use, a new jump would be recognised up to a week late.",
        "**Yearly seasonality cannot be identified** from ten months of one year. If rates normally "
        "move in November and December beyond what market_index shows, the model will miss it.",
        "**The quarter-end rise rests on three examples** (March, June and September). December is an "
        "extrapolation.",
        "**Holidays are not modelled.** Thanksgiving, Christmas and New Year’s Eve fall in the "
        "prediction period, and the training data has no November or December to learn them from.",
        "**The day’s market_index is assumed known at prediction time,** for the validation loads and "
        "the December chart. validation.csv supplies it, but a live forecast would have to predict it.",
        "**Validation inputs are dirtier.** Missing and negative values are two to three times as common "
        "there, and loads with missing weight are predicted less accurately.",
    ]:
        para(text, "List Bullet")

    heading("6. How to reproduce")
    para("From the repository root, after installing requirements.txt. README.md has the full "
         "instructions.", keep=True)
    commands = [
        "python src/train.py      # model comparison, writes reports/metrics.json (about 1 minute)",
        "python src/predict.py    # fits the final model, writes both prediction files",
        "python score.py --predictions validation_predictions.csv \\",
        "    --december-predictions data/december_chart_inputs.csv",
        "python -m pytest tests",
    ]
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    for i, line in enumerate(commands):
        run = p.add_run(line)
        run.font.name, run.font.size = "Courier New", Pt(8.5)
        if i < len(commands) - 1:
            run.add_break()


def to_pdf(path: Path) -> None:
    office = shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(path.parent),
                    str(path)], check=True, timeout=120)


if __name__ == "__main__":
    build()
    target = ROOT / "reports/report.docx"
    doc.save(target)
    to_pdf(target)
