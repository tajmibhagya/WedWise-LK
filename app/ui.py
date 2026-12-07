"""Shared state, theme and components for every page."""
import base64
import copy
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import dressing
import gold
import market
import planner
import predict
from catalog import COSTUME_TYPES, GOLD_SOURCES, JEWELLERY
from costs import gold_jewellery_cost

ASSETS = Path(__file__).resolve().parent / "assets"
BURGUNDY, ROSE, BLUSH, GOLD = "#8a1c4a", "#c98a95", "#f6dfe3", "#b8944f"
# Chart colours, checked for colour-blind separation and contrast. Fixed per category.
SERIES = ["#a8285c", "#c4802d"]
PALETTE = ["#a8285c", "#00917c", "#c4802d", "#6a5acd", "#d9667f", "#4a7c3f", "#2a78a8",
           "#a8612d"]

# Black look: the whole page is inverted, which also covers tables and charts that cannot be
# recoloured with CSS. Photos are inverted a second time so they look normal.
DARK_CSS = """
<style>
html { filter: invert(1) hue-rotate(180deg); background: #fff; }
img { filter: invert(1) hue-rotate(180deg); }
</style>
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&display=swap');
h1, h2, h3 { font-family: 'Cormorant Garamond', Georgia, serif !important; color: #5e1233; }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 4.5rem;
  background: rgba(255, 250, 250, .86); flex: 1 0 auto; height: max-content;
  min-height: 100vh; }
[data-testid="stHeader"] { background: rgba(255, 244, 246, .92); }
.hero { display: grid; grid-template-columns: 1.05fr 1fr; gap: 2rem; align-items: center;
  padding: 2.4rem; border-radius: 28px; border: 1px solid #ecd3c6;
  background: linear-gradient(135deg, #fffaf5 0%, #f8e3e7 60%, #f3d3da 100%);
  box-shadow: 0 18px 50px rgba(138, 28, 74, .12); animation: rise .6s ease both; }
.hero h1 { font-size: clamp(2.8rem, 6vw, 4.6rem); margin: 0; padding: 0; line-height: 1; }
.hero .tag { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.65rem;
  color: #8a6a24; margin: .6rem 0; line-height: 1.25; }
.hero img { width: 100%; border-radius: 20px; }
[data-testid="stImage"] img { border-radius: 16px; }
.eyebrow { display: inline-block; font-size: .72rem; letter-spacing: .18em; text-transform: uppercase;
  color: #8a1c4a; background: #fff; border: 1px solid #e8c9bd; border-radius: 99px;
  padding: .25rem .8rem; margin-bottom: .7rem; }
.banner { display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
  padding: 1.4rem 1.8rem; border-radius: 22px; margin-bottom: .6rem; border: 1px solid #ecd3c6;
  background: linear-gradient(120deg, #fffaf5, #f6dfe3); animation: rise .5s ease both; }
.banner h1 { margin: 0; padding: 0; font-size: clamp(2rem, 4vw, 2.9rem); }
.banner p { margin: .35rem 0 0; max-width: 40rem; }
.banner img { height: 130px; width: 195px; object-fit: cover; border-radius: 14px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem;
  margin-bottom: 1rem; }
.card { background: #fff; border: 1px solid #eddcd3; border-radius: 18px; padding: 1.1rem 1.2rem;
  box-shadow: 0 4px 18px rgba(138, 28, 74, .07); transition: transform .2s, box-shadow .2s; }
.card:hover { transform: translateY(-4px); box-shadow: 0 14px 32px rgba(138, 28, 74, .15); }
.card img { width: 100%; aspect-ratio: 3 / 2; object-fit: cover; border-radius: 12px;
  margin-bottom: .6rem; }
.card h4 { margin: 0 0 .3rem; padding: 0; color: #8a1c4a; }
.card p { margin: 0; font-size: .92rem; }
.card .num { display: inline-grid; place-items: center; width: 2.4rem; height: 2.4rem;
  border-radius: 50%; background: #f6dfe3; color: #8a1c4a; font-weight: 700; margin-bottom: .5rem; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem;
  margin: .4rem 0 1rem; text-align: center; }
.stats div { padding: .9rem; border-radius: 16px; background: #5e1233; color: #fbe9ec; }
.stats b { display: block; font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2.1rem;
  color: #f0d79a; line-height: 1.1; }
.meter { background: #fff; border: 1px solid #eddcd3; border-radius: 18px; padding: 1rem 1.2rem; }
.meter .row { display: flex; justify-content: space-between; flex-wrap: wrap; gap: .4rem;
  margin-bottom: .55rem; }
.meter .track { height: 14px; border-radius: 99px; background: #f3e6e9; overflow: hidden; }
.meter .fill { height: 100%; border-radius: 99px; animation: grow .9s ease both; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #eddcd3; border-radius: 16px;
  padding: .85rem 1.1rem; box-shadow: 0 3px 14px rgba(138, 28, 74, .06); }
[data-testid="stMetricValue"] { font-size: clamp(1.3rem, 2.3vw, 1.9rem); color: #5e1233; }
[data-testid="stButton"] button { transition: transform .15s, box-shadow .15s; min-height: 2.7rem; }
[data-testid="stButton"] button:hover { transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(138, 28, 74, .2); }
[data-testid="stExpander"] details { background: #fff; border-radius: 14px; }
[data-testid="stTab"] { font-weight: 600; padding: .4rem .2rem; }
[data-testid="stCheckbox"] label > span:first-of-type,
[data-testid="stCheckbox"] label > div:first-of-type { border-radius: 5px !important; }
.shares { background: #fff; border: 1px solid #eddcd3; border-radius: 18px; padding: .4rem 1.2rem; }
.shares .item { padding: .6rem 0; border-bottom: 1px solid #f3e6e9; }
.shares .item:last-child { border: 0; }
.shares .row { display: flex; justify-content: space-between; gap: .8rem; margin-bottom: .35rem; }
.shares .track { height: 8px; border-radius: 99px; background: #f3e6e9; }
.shares .fill { height: 100%; border-radius: 99px; }
.shares .none { color: #7a6a70; font-size: .88rem; }
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { width: 0; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
@media (max-width: 760px) { .hero { grid-template-columns: 1fr; padding: 1.3rem; }
  .banner { padding: 1.1rem 1.2rem; } .banner img { display: none; } }
</style>
"""


def banner(title, subtitle, art, eyebrow="WedWise LK"):
    """Page header. Texts are fixed strings written in this project."""
    st.html(f'<div class="banner"><div><span class="eyebrow">{eyebrow}</span><h1>{title}</h1>'
            f'<p>{subtitle}</p></div><img src="{image(art)}" alt=""></div>')


def budget_meter(estimate):
    """How much of the budget the estimate uses. Status is shown by icon and words too."""
    used = estimate.total / estimate.budget if estimate.budget > 0 else 0
    if used > 1:
        colour, status = "#b3261e", "⚠ Over budget"
    elif used > 0.9:
        colour, status = "#9a6700", "● Close to your limit"
    else:
        colour, status = "#2e7d4f", "✓ Within budget"
    st.html(f'<div class="meter"><div class="row"><b style="color:{colour}">{status}</b>'
            f'<span>{used:.0%} of {money(estimate.budget)} used</span></div>'
            f'<div class="track" role="img" aria-label="{used:.0%} of budget used">'
            f'<div class="fill" style="width:{min(used, 1):.1%};background:{colour}"></div>'
            '</div></div>')


def category_shares(totals):
    """Each category's amount and share as a list that fits narrow screens."""
    total = totals.sum()
    rows = []
    for (name, value), colour in zip(totals.items(), PALETTE):
        if value <= 0:
            continue
        share = value / total
        rows.append(f'<div class="item"><div class="row"><span>{name}</span>'
                    f'<span><b>{money(value)}</b> · {share:.0%}</span></div><div class="track">'
                    f'<div class="fill" style="width:{share:.1%};background:{colour}"></div>'
                    '</div></div>')
    empty = [name for name, value in totals.items() if value <= 0]
    if empty:
        rows.append(f'<div class="item none">Nothing added yet: {", ".join(empty)}.</div>')
    st.html(f'<div class="shares">{"".join(rows)}</div>')


def lkr_column():
    return st.column_config.NumberColumn(format="localized")


@st.cache_resource
def load_model():
    return predict.load()


@st.cache_data
def load_data():
    return planner.load_data()


def init_state():
    st.session_state.setdefault("plan", planner.default_plan())
    st.session_state.setdefault("submitted", False)


def plan():
    return st.session_state.plan


def current_estimate():
    model, info = load_model()
    return planner.estimate(plan(), load_data(), model, info)


def draft():
    return copy.deepcopy(plan())


def money(value):
    return f"LKR {value:,.0f}"


def field(widget, label, name, default, **kwargs):
    """A widget that starts from the saved value each time its page is opened."""
    key = f"w_{name}"
    st.session_state.setdefault(key, default)
    return widget(label, key=key, **kwargs)


def amount(label, name, default, step=5000, **kwargs):
    return int(field(st.number_input, label, name, int(default), min_value=0, step=step,
                     **kwargs))


def picture(name):
    """Path of a picture: the photo if there is one, otherwise the drawing."""
    photo = ASSETS / f"{name}.jpg"
    return str(photo if photo.exists() else ASSETS / f"{name}.svg")


def image(name):
    """Data URI of a picture. A photo named <name>.jpg or .png replaces the illustration."""
    for suffix, mime in [("jpg", "jpeg"), ("png", "png"), ("svg", "svg+xml")]:
        path = ASSETS / f"{name}.{suffix}"
        if path.exists():
            return f"data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return ""


def background_css():
    """The blurred, pink-washed photo behind every page."""
    return ("<style>.stApp { background: #fbe9ec url('" + image("background")
            + "') center / cover fixed; }</style>")


def cards(entries):
    """Responsive card grid. Entries are trusted HTML written in this project."""
    st.html(CSS + '<div class="grid">'
            + "".join(f'<div class="card">{e}</div>' for e in entries) + "</div>")


def empty_state(what):
    with st.container(border=True, horizontal_alignment="center"):
        st.image(picture("invitation"), width=300)
        st.info(f"You have not submitted a wedding plan yet, so there is no {what} to show.")
        start = st.button("Start Planning", type="primary", key="empty_start")
    if start:
        st.switch_page("views/plan.py")


# ---------------------------------------------------------------- service inputs
def photo_label(photos, record_id):
    if record_id is None:
        return "My own quote"
    if record_id == "grid":
        return "Estimate from the rate table"
    row = photos.loc[record_id]
    where = "district not stated" if pd.isna(row.district) else row.district
    return f"{row.provider_name} ({where}) · {row.package_name} · {money(row.price_lkr)}"


def service_item(item, target, force=False):
    """Selection controls for one service, saved into target['items']."""
    state = dict(target["items"].get(item.key, {}))
    text = {"bridal_outfit": "Include a bridal outfit",
            "makeup": "Include bridal make-up and hair"}.get(
        item.key, f"Add {item.label.lower()} to my plan")
    on = field(st.checkbox, text, f"on_{item.key}",
               state.get("on", False)) if not force else True
    state["on"] = on
    if on and item.key in ("bridal_outfit", "makeup"):
        saved = state.get("source", "quote" if state.get("price", 0) > 0 else "table")
        state["source"] = field(st.radio, f"{item.label}: price from", f"source_{item.key}", saved,
                                options=list(PRICE_FROM), format_func=PRICE_FROM.get,
                                horizontal=True)
        if state["source"] == "table":
            inputs = outfit_inputs if item.key == "bridal_outfit" else makeup_inputs
            inputs(target, state)
            target["items"][item.key] = state
            return
    if on and item.key in ("photography", "videography"):
        media_inputs(item, target, state)
    elif on:
        if item.costume:
            state["how"] = field(st.radio, f"{item.label}: type", f"how_{item.key}",
                                 state.get("how", COSTUME_TYPES[0]), options=COSTUME_TYPES,
                                 horizontal=True)
        label = {"event": f"{item.label}: your quote (LKR)",
                 "guest": f"{item.label}: price per guest (LKR)",
                 "card": "Price per invitation card (LKR)"}[item.unit]
        state["price"] = amount(label, f"price_{item.key}", state.get("price", 0),
                                step={"event": 5000, "guest": 50, "card": 10}[item.unit])
        if item.unit == "card":
            saved = state.get("quantity")
            state["quantity"] = amount(
                "Number of invitation cards", f"qty_{item.key}",
                target["guests"] // 2 if saved is None else saved, step=10)
    target["items"][item.key] = state


PRICE_FROM = {"table": "Estimate from the bridal price data", "quote": "My own quote"}
MEDIA_FROM = {"grid": "Estimate from my details", "studio": "A published studio package",
              "quote": "My own quote"}


def media_inputs(item, target, state):
    """Photography or videography: an estimate from the details, a studio package or a quote."""
    key = item.key
    photos = load_data().photos
    if key == "videography":
        photos = photos[photos.video == "yes"]
    # the rate table is for photography; videography has studio prices only
    sources = [s for s in MEDIA_FROM if s != "grid" or key == "photography"]
    saved = state.get("package")
    if saved == "grid":
        current = "grid"
    elif saved is not None:
        current = "studio"
    elif state.get("price", 0) > 0 or "package" in state:
        current = "quote"
    else:
        current = sources[0]
    source = field(st.radio, f"{item.label}: price from", f"source_{key}", current,
                   options=sources, format_func=MEDIA_FROM.get, horizontal=True)
    if source == "grid":
        state["package"] = "grid"
        state["grid"] = grid_inputs(target, state)
        return
    if source == "studio":
        state["package"] = studio_inputs(key, photos, target, saved)
        return
    state["package"] = None
    state["price"] = amount(f"{item.label}: your quote (LKR)", f"price_{key}",
                            state.get("price", 0))


def studio_inputs(key, photos, target, saved):
    """Narrow the published packages by what they state, then choose one."""
    hours = pd.to_numeric(photos.hours_min, errors="coerce")
    a, b, c = st.columns(3)
    with a:
        need_hours = field(st.selectbox, "Coverage needed", f"{key}_hours", 0,
                           options=[0, 3, 6, 8, 10],
                           format_func=lambda h: "Any" if h == 0 else f"At least {h} hours")
    with b:
        drone = field(st.checkbox, "Drone listed", f"{key}_drone", False)
    with c:
        album = field(st.checkbox, "Printed album listed", f"{key}_album", False)
    match = pd.Series(True, index=photos.index)
    if need_hours:
        match &= hours >= need_hours
    if drone:
        match &= photos.drone == "yes"
    if album:
        match &= photos.print_album == "yes"
    found = photos[match]
    if found.empty:
        st.warning("No published package states all of these. Packages that do not mention a "
                   "detail are left out. Loosen a choice or enter your own quote.")
        return None
    order = list(found.assign(local=found.district != target["district"])
                 .sort_values(["local", "price_lkr"]).index)
    name = f"{key}_package"
    if st.session_state.get(f"w_{name}") not in order:
        st.session_state.pop(f"w_{name}", None)
    chosen = field(st.selectbox, f"Package ({len(order)} match)", name,
                   saved if saved in order else order[0], options=order,
                   format_func=lambda i: photo_label(photos, i))
    row = photos.loc[chosen]
    notes = "" if pd.isna(row.notes) else f" {row.notes}."
    st.caption(f"{row.price_type.capitalize()} price, collected {row.collection_date}, not "
               f"verified.{notes} [Source page]({row.source_url})")
    return chosen


def _pick(label, name, default, options, widget=None):
    """A choice that falls back to the first option when the saved one is no longer offered."""
    if st.session_state.get(f"w_{name}") not in options:
        st.session_state.pop(f"w_{name}", None)
    return field(widget or st.selectbox, label, name,
                 default if default in options else options[0], options=options)


def outfit_inputs(target, state):
    data = load_data().dressing
    choice = dressing.outfit_choice(state, target["level"])
    a, b, c = st.columns(3)
    with a:
        state["style"] = _pick("Bridal style", "outfit_style", choice["style"], dressing.STYLES)
    with b:
        state["outfit"] = _pick("Outfit", "outfit_type", choice["outfit"],
                                dressing.outfit_types(data, state["style"]))
    with c:
        state["fabric"] = _pick("Fabric", "outfit_fabric", choice["fabric"], dressing.FABRICS)
    a, b = st.columns(2)
    with a:
        state["how"] = field(st.radio, "Rent, buy or custom-made", "how_bridal_outfit",
                             choice["how"], options=COSTUME_TYPES, horizontal=True)
    with b:
        state["range"] = field(st.radio, "Outfit price range", "outfit_range", choice["range"],
                               options=dressing.RANGES, horizontal=True)
    columns = st.columns(3)
    for column, how in zip(columns, COSTUME_TYPES):
        price = dressing.outfit_price(data, target["district"], state["outfit"], how,
                                      state["range"], state["fabric"])
        mark = " (your choice)" if how == state["how"] else ""
        column.metric(f"{how}{mark}", money(price))
    st.caption(f"Estimates for {target['district']}. In this data the bridal style only limits "
               "which outfits are offered; colour, age and season do not change the price, so they "
               "are not asked.")


def makeup_inputs(target, state):
    data = load_data().dressing
    choice = dressing.makeup_choice(state, target["level"])
    a, b = st.columns(2)
    with a:
        state["package"] = field(st.radio, "Make-up package", "makeup_package", choice["package"],
                                 options=dressing.PACKAGES, horizontal=True)
        state["trial"] = field(st.checkbox, "Trial make-up", "makeup_trial", choice["trial"])
    with b:
        state["artist"] = field(st.radio, "Make-up artist level", "makeup_artist",
                                choice["artist"], options=dressing.ARTISTS, horizontal=True)
        state["home"] = field(st.checkbox, "Artist comes to my home", "makeup_home",
                              choice["home"])
    st.metric("Estimated make-up price",
              money(dressing.makeup_price(data, target["district"], state["package"],
                                          state["artist"], state["trial"], state["home"])))
    if target["level"] == "Budget":
        st.caption("The make-up data has no Budget package, so Normal is the lowest.")


def grid_inputs(target, state):
    """Options of the photography rate table. Returns the choices."""
    grid = load_data().photo_grid
    options = planner.grid_options(target, state)
    labels = {"Wedding Package": "Photography level", "Venue Type": "Setting",
              "Wedding Duration": "Coverage", "Same-day Guest Service": "Same-day guest service"}
    columns = st.columns(4)
    for i, name in enumerate(n for n in market.GRID_OPTIONS
                             if n not in ("District", "Guest Count")):
        choices = list(grid.index.levels[market.GRID_OPTIONS.index(name)])
        with columns[i % 4]:
            options[name] = field(st.selectbox, labels.get(name, name), f"grid_{name}",
                                  options[name], options=choices)
    price = market.photography_price(grid, target["district"], target["guests"], options)
    st.metric("Estimated photography price", money(price))
    step = market.grid_guests(grid, target["guests"])
    st.caption(f"Looked up for {target['district']} and {step} guests in a price table supplied "
               "with this project. It is not a vendor quote, and its source is not recorded.")
    if target["level"] == "Luxury":
        st.caption("The table has no Luxury level, so Premium is suggested.")
    if not 100 <= target["guests"] <= 500:
        st.warning(f"The table covers 100 to 500 guests. The {step}-guest price is used.")
    return options


def jewellery_inputs(target):
    target["jewellery"] = field(st.radio, "Jewellery preference", "jewellery",
                                target["jewellery"], options=JEWELLERY, horizontal=True)
    if target["jewellery"] == "Gold (calculate)":
        a, b = st.columns(2)
        with a:
            target["grams"] = float(field(st.number_input, "Total gold weight in grams", "grams",
                                          float(target["grams"]), min_value=0.0, step=1.0))
            st.caption(f"{target['grams'] / gold.GRAMS_PER_PAWN:.2f} pawns (1 pawn = 8 g)")
        with b:
            target["karat"] = field(st.selectbox, "Purity (karat)", "karat", target["karat"],
                                    options=[24, 22, 21, 18])
        a, b = st.columns(2)
        with a:
            target["making"] = amount("Making charges", "making", target["making"], step=1000)
        with b:
            target["stones"] = amount("Stones and other charges", "stones", target["stones"],
                                      step=1000)
        target["gold_source"] = field(
            st.radio, "Which gold rate should be used?", "gold_source", target["gold_source"],
            options=list(GOLD_SOURCES), format_func=GOLD_SOURCES.get, horizontal=True)
        if target["gold_source"] == "own":
            target["gold_rate"] = amount("24K gold rate per pawn (8 g)", "gold_rate",
                                         target["gold_rate"], step=1000)
        gold_outlook(target)
    elif target["jewellery"] == "Rental or imitation":
        target["jewellery_rental"] = amount("Rental or imitation set: your quote (LKR)",
                                            "jewellery_rental", target["jewellery_rental"],
                                            step=1000)


def gold_outlook(target):
    """Today's and the wedding-date value of the gold the user entered."""
    outlook = gold.forecast(load_data().gold, target["date"])

    def value(rate):
        return gold_jewellery_cost(rate, target["grams"], target["karat"], target["making"],
                                   target["stones"])

    a, b = st.columns(2)
    a.metric(f"Your jewellery at the {outlook['latest_date']:%d %b %Y} rate",
             money(value(outlook["latest"])))
    b.metric(f"Forecast for {target['date']:%d %b %Y}", money(value(outlook["price"])))
    st.caption(
        f"24K per pawn: {money(outlook['latest'])} latest, {money(outlook['price'])} forecast. "
        f"Indicative historical-error band: {money(value(outlook['low']))} to "
        f"{money(value(outlook['high']))}. It is not a calibrated prediction interval. "
        "The forecast follows the long-run average growth since 2020. Gold can fall as well as "
        "rise, and jewellers' retail rates can differ.")
    if outlook["beyond_tested"]:
        st.warning("This date is more than two years ahead of the data, further than the "
                   "forecast has been tested.")


def gold_chart(when):
    """Price history (24K per pawn) and the forecast up to the wedding date."""
    series = load_data().gold
    outlook = gold.forecast(series, when)
    past = series.resample("W").last().dropna()
    past.iloc[-1] = series.iloc[-1]
    past.index = past.index[:-1].append(series.index[-1:])
    history = pd.DataFrame({"date": past.index, "price": past.values, "series": "Past price"})
    ahead = pd.date_range(series.index[-1], max(pd.Timestamp(when), series.index[-1]), periods=20)
    points = [gold.forecast(series, d.date()) for d in ahead]
    future = pd.DataFrame({"date": ahead, "price": [p["price"] for p in points],
                           "low": [p["low"] for p in points],
                           "high": [p["high"] for p in points], "series": "Forecast"})
    y = alt.Y("price:Q", title="24K LKR per pawn")
    colour = alt.Color("series:N", scale=alt.Scale(domain=["Past price", "Forecast"],
                                                   range=[BURGUNDY, GOLD]),
                       legend=alt.Legend(title=None, orient="top"))
    lines = alt.Chart(pd.concat([history, future])).mark_line().encode(
        x=alt.X("date:T", title=None), y=y, color=colour,
        tooltip=["date:T", alt.Tooltip("price:Q", format=",.0f"), "series:N"])
    band = alt.Chart(future).mark_area(color=GOLD, opacity=0.2).encode(
        x="date:T", y="low:Q", y2="high:Q")
    st.altair_chart(band + lines, width="stretch")
    return outlook


# ---------------------------------------------------------------- charts
def _axis():
    return alt.Axis(labelLimit=240, labelOverlap=False)


def donut(values):
    data = values[values > 0].rename("value").rename_axis("name").reset_index()
    data["share"] = data.value / data.value.sum()
    chart = alt.Chart(data).mark_arc(innerRadius=70, cornerRadius=4, padAngle=0.015).encode(
        theta="value:Q",
        color=alt.Color("name:N", scale=alt.Scale(domain=list(data.name), range=[
            PALETTE[values.index.get_loc(n)] for n in data.name]),
                        legend=alt.Legend(title=None, orient="bottom", columns=2,
                                          labelLimit=220)),
        tooltip=[alt.Tooltip("name:N", title="Category"),
                 alt.Tooltip("value:Q", title="LKR", format=",.0f"),
                 alt.Tooltip("share:Q", title="Share", format=".1%")])
    st.altair_chart(chart.properties(height=360), width="stretch")


def bars(values, title="LKR", color=SERIES[0]):
    data = values.rename("value").rename_axis("name").reset_index()
    chart = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=4).encode(
        x=alt.X("value:Q", title=title),
        y=alt.Y("name:N", title=None, sort=None, axis=_axis()),
        tooltip=[alt.Tooltip("name:N", title="Item"),
                 alt.Tooltip("value:Q", title=title, format=",.0f")])
    st.altair_chart(chart, width="stretch")


def grouped_bars(frame, title="LKR"):
    """One group per row of the frame, one bar per column."""
    data = frame.rename_axis("name").reset_index().melt("name", var_name="series")
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("value:Q", title=title),
        y=alt.Y("name:N", title=None, sort=list(frame.index), axis=_axis()),
        yOffset=alt.YOffset("series:N", sort=list(frame.columns)),
        color=alt.Color("series:N", sort=list(frame.columns),
                        scale=alt.Scale(range=SERIES),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["name:N", "series:N", alt.Tooltip("value:Q", format=",.0f")])
    st.altair_chart(chart, width="stretch")


def guest_chart(costs, budget, chosen):
    """Total cost against guest numbers, with the budget as a dashed line."""
    base = alt.Chart(costs).encode(
        x=alt.X("guests:Q", title="Number of guests"),
        y=alt.Y("total:Q", title="Estimated total (LKR)", scale=alt.Scale(zero=True)),
        tooltip=["guests:Q", alt.Tooltip("total:Q", title="LKR", format=",.0f")])
    line = base.mark_line(color=SERIES[0],
                          point=alt.OverlayMarkDef(color=SERIES[0], size=60))
    here = base.mark_point(size=220, filled=True, color=SERIES[0]).transform_filter(
        alt.datum.guests == chosen)
    limit = alt.Chart(pd.DataFrame({"budget": [budget]})).mark_rule(
        color="#7a6a70", strokeDash=[6, 4]).encode(y="budget:Q")
    st.altair_chart((limit + line + here).properties(height=340), width="stretch")


def show_warnings(estimate):
    for text in estimate.warnings:
        st.warning(text)
    if estimate.unpriced:
        st.warning("Selected but not priced yet, so not counted: "
                   + ", ".join(estimate.unpriced) + ".")
