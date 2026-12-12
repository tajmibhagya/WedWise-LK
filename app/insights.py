"""Dashboard charts on the gold prices, the models and the collected price data.

Every value is read or computed from project files. Each chart has one measure and one axis.
"""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import gold
import ui
from evaluation import TAUGHT_IN_LECTURES

ROOT = ui.ASSETS.parents[1]
KINDS = ["Not in lectures", "Lecture model or baseline"]
DOWN = "#00917c"


def show(chart, height=None):
    st.altair_chart(chart.properties(height=height) if height else chart, width="stretch")


def ranked(frame, column, title, fmt, ascending=True, kinds=True):
    """Sorted horizontal bars with the value written at the end of each bar."""
    data = frame.dropna(subset=[column]).sort_values(column, ascending=ascending)
    # the axis starts at zero, with room beyond the longest bar for its value
    low, high = min(float(data[column].min()), 0), max(float(data[column].max()), 0)
    room = (high - low) * .24
    domain = [low - room if low < 0 else 0, high + room if high > 0 else 0]
    base = alt.Chart(data).encode(
        y=alt.Y("name:N", title=None, sort=list(data["name"]), axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X(f"{column}:Q", title=title, scale=alt.Scale(domain=domain, nice=False)),
        tooltip=[alt.Tooltip("name:N", title="Name"),
                 alt.Tooltip(f"{column}:Q", title=title, format=fmt)])
    colour = (alt.Color("kind:N", scale=alt.Scale(domain=KINDS, range=ui.SERIES),
                        legend=alt.Legend(title=None, orient="top"))
              if kinds else alt.value(ui.SERIES[0]))
    negative = alt.datum[column] < 0
    labels = base.mark_text(color="#2b1b22").encode(text=alt.Text(f"{column}:Q", format=fmt))
    show(base.mark_bar(cornerRadiusEnd=4).encode(color=colour)
         + labels.transform_filter(~negative).mark_text(align="left", dx=4, color="#2b1b22")
         + labels.transform_filter(negative).mark_text(align="right", dx=-4, color="#2b1b22"),
         alt.Step(28))


# ---------------------------------------------------------------- gold
def gold_tab(when):
    series = ui.load_data().gold
    st.subheader("Gold price changes and forecast (24K, per pawn)")
    outlook = ui.gold_chart(when)
    year_ago = series[series.index <= series.index[-1] - pd.DateOffset(years=1)].iloc[-1]
    a, b, c = st.columns(3)
    a.metric(f"Latest, {series.index[-1]:%d %b %Y}", ui.money(series.iloc[-1]))
    b.metric("Change in one year", f"{series.iloc[-1] / year_ago - 1:+.1%}")
    c.metric(f"Forecast for {when:%d %b %Y}", ui.money(outlook["price"]))

    a, b = st.columns(2)
    with a:
        st.write("**Average price in each year (LKR)**")
        yearly = series.groupby(series.index.year).mean()
        data = pd.DataFrame({"year": yearly.index.astype(str), "price": yearly.values})
        show(alt.Chart(data).mark_bar(color=ui.SERIES[0], cornerRadiusEnd=4).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("price:Q", title="LKR per pawn"),
            tooltip=["year:O", alt.Tooltip("price:Q", format=",.0f")]), 300)
        st.caption(f"{series.index[-1].year} covers only up to {series.index[-1]:%d %B}.")
    with b:
        st.write("**Change from the month before, last 24 months**")
        monthly = series.resample("ME").last().pct_change().dropna().tail(24)
        data = pd.DataFrame({"month": monthly.index, "change": monthly.values,
                             "direction": np.where(monthly >= 0, "Rose", "Fell")})
        show(alt.Chart(data).mark_bar(size=9, cornerRadiusEnd=2).encode(
            x=alt.X("month:T", title=None), y=alt.Y("change:Q", title=None,
                                                    axis=alt.Axis(format="+%")),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Rose", "Fell"],
                                                           range=[ui.SERIES[0], DOWN]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("month:T", format="%b %Y"),
                     alt.Tooltip("change:Q", format="+.1%")]), 300)

        st.caption("Forecast bands use historical backtest errors. The test windows overlap, so the "
                   "bands are indicative only, not calibrated prediction intervals.")

    st.write("**Gold backtest MAPE by forecast horizon (lower is better)**")
    rows = []
    for order, (label, days) in enumerate([("1 month", 30), ("3 months", 90), ("6 months", 180),
                                           ("1 year", 365), ("2 years", 730)]):
        error = gold.backtest(series, days).mean()
        rows += [{"ahead": label, "order": order, "method": "Trend forecast",
                  "error": error["trend"]},
                 {"ahead": label, "order": order, "method": "Price stays the same",
                  "error": error["unchanged"]}]
    show(alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("ahead:O", title="How far ahead", sort=alt.SortField("order"),
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("error:Q", title="MAPE (%)", axis=alt.Axis(format="%")),
        color=alt.Color("method:N", scale=alt.Scale(
            domain=["Trend forecast", "Price stays the same"], range=ui.SERIES),
            legend=alt.Legend(title=None, orient="top")),
        tooltip=["ahead:O", "method:N", alt.Tooltip("error:Q", format=".1%")]), 280)


# ---------------------------------------------------------------- models
def _read(name):
    return json.loads((ROOT / name).read_text())


def model_sets():
    """For each prediction task: the score table, a note and saved test predictions if any."""
    unseen, known = _read("models/model_info.json"), _read("models/known_venue_info.json")
    bridal = _read("reports/dressing_results.json")
    unseen_tests = pd.read_csv(ROOT / "reports" / "out_of_fold_predictions.csv")
    scores = {name: dict(found) for name, found in unseen["results"].items()}
    scores["Nested selection"] = dict(unseen["nested_selection"])
    known_scores = {name: dict(found) for name, found in known["results"].items()}
    known_scores["Nested selection"] = dict(known["nested_selection"])
    evaluated = ("Evaluated table: these scores show how well a model recovers the table's "
                 "own pattern, not real shop prices.")
    sets = {
        "Unseen hotels": (scores, "Unverified published prices. Hotels are held out as groups; "
                  "the nested selection row reports the training-only selection procedure.",
                  unseen_tests),
        "Hotels in the data": (known_scores, "Unverified published prices. These scores apply "
                       "only to hotels already represented in the data.",
                               pd.read_csv(ROOT / "reports" / "known_venue_predictions.csv")),
        "Bridal outfit (evaluated)": (bridal["Bridal outfit"]["results"], evaluated, None),
        "Make-up (evaluated)": (bridal["Make-up"]["results"], evaluated, None),
    }
    best = {"Unseen hotels": "Nested selection", "Hotels in the data": "Nested selection",
            "Bridal outfit (evaluated)": bridal["Bridal outfit"]["best_ensemble"],
            "Make-up (evaluated)": bridal["Make-up"]["best_ensemble"]}
    return sets, best, unseen


def _why_hotel(unseen):
    rule = unseen["final_selection_rule"]
    if rule.get("deployed_override"):
        return (f"A model not taught in the lectures. It tied with {rule['rule_choice']} on the "
                "training-only cross-validation score and had the lowest error on the test hotels, "
                "so its test score is slightly optimistic.")
    return "Chosen as the lowest cross-validation error among models not taught in the lectures."


def final_models(unseen):
    """The two models the app relies on, with the reason each was chosen (from saved results)."""
    choice = _read("reports/comparison/gold_choice.json")
    gold_table = pd.read_csv(ROOT / "reports" / "comparison" / "gold_model_selection.csv",
                             index_col="method")
    nested, median = unseen["nested_selection"], unseen["results"]["Median"]
    learned = gold_table.drop(index=[m for m in gold_table.index if "growth" in m.lower()
                                     or m == "Unchanged"])
    best_learned = learned["mean of horizons"].idxmin()
    hotel_beats = nested["mean_venue_MAE"] < median["mean_venue_MAE"]
    ui.cards([
        f"<h4>Hotel price with food: {unseen['chosen_model']}</h4>"
        f"<p>{_why_hotel(unseen)} "
        f"Tested on {unseen['observed_hotels']} real hotels held out one at a time, its average "
        f"error is LKR {nested['mean_venue_MAE']:,.0f} per guest, against LKR "
        f"{median['mean_venue_MAE']:,.0f} for the median. "
        f"{'It beats the median.' if hotel_beats else 'It does not clearly beat the median, so treat it as a rough guide.'}</p>",
        f"<h4>Gold price: {choice['chosen']}</h4>"
        f"<p>Fifteen methods were compared at 1, 3 and 6 months. This simple trend rule has an "
        f"average error of {gold_table.loc[choice['chosen'], 'mean of horizons']:.1f}%, lower than "
        f"every learned model (the best, {best_learned}, has "
        f"{gold_table.loc[best_learned, 'mean of horizons']:.1f}%). It is not a machine learning "
        f"model: the learned models lost the test.</p>"])


def gold_models():
    table = pd.read_csv(ROOT / "reports" / "comparison" / "gold_model_selection.csv")
    st.caption("Average forecast error over 1, 3 and 6 months, from a rolling backtest "
               "(lower is better). See notebooks/gold_model_selection.ipynb.")
    ranked(table.rename(columns={"method": "name"}), "mean of horizons", "Average error (%)",
           ".1f", kinds=False)
    st.write("**Error at each horizon (%)**")
    st.dataframe(table.rename(columns={"method": "Method"}).set_index("Method").round(2),
                 width="stretch")


def models_tab():
    sets, best, unseen = model_sets()
    final_models(unseen)
    task = ui.field(st.pills, "Prediction task", "chart_task", "Unseen hotels",
                    options=[*sets, "Gold price"]) or "Unseen hotels"
    if task == "Gold price":
        return gold_models()
    results, note, tests = sets[task]
    st.caption(note)
    frame = pd.DataFrame(results).T.rename_axis("name").reset_index()
    frame["kind"] = np.where(frame["name"].isin(TAUGHT_IN_LECTURES), KINDS[1], KINDS[0])

    a, b = st.columns(2)
    with a:
        st.write("**MAE: average error in LKR (lower is better)**")
        ranked(frame, "MAE", "MAE (LKR)", ",.0f")
        st.write("**R² (1 is perfect, below 0 is worse than guessing the average)**")
        ranked(frame, "R2", "R²", ".4f", ascending=False)
    with b:
        st.write("**RMSE: penalises large errors (lower is better)**")
        ranked(frame, "RMSE", "RMSE (LKR)", ",.0f")
        st.write("**MAPE: mean absolute percentage error (lower is better)**")
        ranked(frame, "MAPE_pct", "MAPE (%)", ".1f")

    if tests is not None:
        model = best[task]
        prediction_column = "selected_prediction" if model == "Nested selection" else model
        st.write(f"**Real price against predicted price: {model}**")
        data = pd.DataFrame({"actual": tests.actual, "predicted": tests[prediction_column],
                             "venue": tests.venue})
        limits = [float(data[["actual", "predicted"]].min().min()) * .9,
                  float(data[["actual", "predicted"]].max().max()) * 1.05]
        x = alt.X("actual:Q", title="Real price per guest (LKR)",
                  scale=alt.Scale(domain=limits))
        points = alt.Chart(data).mark_circle(size=90, color=ui.SERIES[0], opacity=.75).encode(
            x=x, y=alt.Y("predicted:Q", title="Predicted (LKR)", scale=alt.Scale(domain=limits)),
            tooltip=["venue:N", alt.Tooltip("actual:Q", format=",.0f"),
                     alt.Tooltip("predicted:Q", format=",.0f")])
        line = alt.Chart(pd.DataFrame({"actual": limits, "predicted": limits})).mark_line(
            color="#7a6a70", strokeDash=[5, 4]).encode(x=x, y="predicted:Q")
        show(line + points, 380)
        st.caption("A perfect prediction would sit on the dashed line.")

    if task == "Unseen hotels":
        a, b = st.columns(2)
        with a:
            if unseen["mean_abs_shap"]:
                st.write("**What the model relies on (average effect, LKR)**")
                features = pd.Series(unseen["mean_abs_shap"]).head(8)
                features.index = features.index.str.replace("_", " ")
                ranked(features.rename("value").rename_axis("name").reset_index(), "value",
                       "LKR per guest", ",.0f", ascending=False, kinds=False)
            else:
                st.write("This model type does not give a feature breakdown.")
        with b:
            st.write(f"**{unseen['chosen_model']} error at each hotel (MAE, LKR)**")
            venues = pd.Series(unseen["mae_by_venue"])
            ranked(venues.rename("value").rename_axis("name").reset_index(), "value",
                   "MAE (LKR)", ",.0f", kinds=False)


# ---------------------------------------------------------------- market
def market_tab():
    data = ui.load_data()
    hotels = data.hotels
    st.subheader("Hotel packages we collected")
    a, b = st.columns(2)
    with a:
        st.write("**How prices per guest are spread**")
        show(alt.Chart(hotels[["price_lkr"]]).mark_bar(color=ui.SERIES[0], binSpacing=2,
                                                       cornerRadiusEnd=3).encode(
            x=alt.X("price_lkr:Q", bin=alt.Bin(step=2000), title="LKR per guest"),
            y=alt.Y("count():Q", title="Packages"),
            tooltip=[alt.Tooltip("price_lkr:Q", bin=alt.Bin(step=2000), title="LKR per guest"),
                     alt.Tooltip("count():Q", title="Packages")]), 300)
    with b:
        st.write("**Median price per guest by district**")
        grouped = hotels.groupby("district").price_lkr.agg(["median", "count"])
        grouped["name"] = [f"{d} ({int(n)})" for d, n in zip(grouped.index, grouped["count"])]
        ranked(grouped, "median", "LKR per guest", ",.0f", ascending=False, kinds=False)
    st.caption(f"{len(hotels)} per-guest prices, not verified. The number of prices is in "
               "brackets; medians of very few prices mean little. Tax bases and years differ.")

    st.write("**Median price per guest at each hotel**")
    by_hotel = hotels.groupby("provider_name").price_lkr.median().rename("value")
    ranked(by_hotel.rename_axis("name").reset_index(), "value", "LKR per guest", ",.0f",
           ascending=False, kinds=False)

    st.subheader("Photography packages")
    photos = data.photos.assign(
        name=data.photos.provider_name + " · " + data.photos.package_name)
    ranked(photos.drop_duplicates("name"), "price_lkr", "LKR", ",.0f", kinds=False)

    st.subheader("Bridal prices (evaluated tables)")
    a, b = st.columns(2)
    with a:
        st.write("**Median outfit price: rent, buy or custom-made**")
        costume = data.dressing.costume
        _heat(costume.groupby(["Outfit Status", "Price Range"])["Price (LKR)"].median(),
              ["Rent", "Buy", "Custom-made"], ["Budget", "Normal", "Premium", "Luxury"])
    with b:
        st.write("**Median make-up price: artist level and package**")
        makeup = data.dressing.makeup.rename("price").reset_index()
        _heat(makeup.groupby(["Makeup Artist Level", "Bridal Package"]).price.median(),
              ["Beginner", "Professional", "Celebrity"], ["Normal", "Premium", "Luxury"])


def _heat(values, rows, columns):
    """A one-hue grid with the value written in each cell."""
    data = values.rename("price").reset_index()
    data.columns = ["row", "column", "price"]
    base = alt.Chart(data).encode(
        x=alt.X("column:O", sort=columns, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("row:O", sort=rows, title=None),
        tooltip=["row:O", "column:O", alt.Tooltip("price:Q", format=",.0f")])
    middle = float(data.price.min() + data.price.max()) / 2
    show(base.mark_rect(stroke="#fffdfb", strokeWidth=2).encode(
        color=alt.Color("price:Q", scale=alt.Scale(range=["#fbe3e8", "#8a1c4a"]), legend=None))
        + base.mark_text(fontSize=13).encode(
            text=alt.Text("price:Q", format=",.0f"),
            color=alt.condition(alt.datum.price > middle, alt.value("white"),
                                alt.value("#2b1b22"))), 220)
