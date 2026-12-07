import streamlit as st

import planner
import ui
from catalog import BRANCHES, LEVELS

st.html(ui.CSS + f"""
<div class="hero">
  <div>
    <span class="eyebrow">Sri Lankan wedding planner</span>
    <h1>WedWise LK</h1>
    <div class="tag">Plan the day you dream of, within the budget you have.</div>
    <p>A wedding planning guide for couples in Sri Lanka. Compare a hotel reception with a home
    wedding, collect every cost in one place, and see how your choices change the total.</p>
  </div>
  <img src="{ui.image('hero')}" alt="A couple on the poruwa during the ceremony">
</div>
""")

a, _ = st.columns([1, 4])
if a.button("Start Planning", type="primary", width="stretch"):
    st.switch_page("views/plan.py")

data = ui.load_data()
st.html(f"""<div class="stats">
  <div><b>{len(data.venues)}</b>venues listed</div>
  <div><b>{len(data.coverage)}</b>districts to choose from</div>
  <div><b>{len(BRANCHES)}</b>cost areas covered</div>
  <div><b>{len(data.hotels)}</b>hotel prices for the model</div>
</div>""")

st.header("Your planning journey")
steps = [("1", "Set the basics", "Home or hotel, package level, district, date, guests and budget."),
         ("2", "Add what you need", "Dressing, jewellery, poruwa, photography, cake, transport and more."),
         ("3", "See your estimate", "Every price is labelled: model, published, calculated or yours."),
         ("4", "Adjust and compare", "Use the dashboard to find the biggest costs and trim them.")]
ui.cards(f'<div class="num">{n}</div><h4>{t}</h4><p>{d}</p>' for n, t, d in steps)

st.header("Wedding package levels")
st.write("Choose **where** you celebrate (home or hotel) and, separately, **how grand** the menu "
         "is. For a hotel wedding the level sets the menu the model prices.")
bands = planner.published_bands(data)
entries = []
for level in LEVELS:
    menu = planner.level_menu(data, level)
    band = bands.loc[level]
    entries.append(
        f"<h4>{level}</h4><p>{sum(menu.values())} menu dishes, {menu['desserts']} desserts</p>"
        f"<p>Published hotel prices in this quarter of our data:<br>"
        f"<b>{ui.money(band['min'])} – {ui.money(band['max'])}</b> per guest</p>")
ui.cards(entries)
st.caption(f"Quarters of {int(bands['count'].sum())} published per-person prices from "
           f"{planner.BAND_FROM_YEAR} onwards or undated. Tax bases differ and some prices have "
           "expired. These are not offers.")

st.header("What you can budget for")
ui.cards(f'<img src="{ui.image(b.key)}" alt=""><h4>{b.name}</h4><p>{b.summary}</p>'
         for b in BRANCHES)

st.header("How WedWise LK helps couples")
ui.cards(f"<h4>{t}</h4><p>{d}</p>" for t, d in [
    ("One plan, one total", "Every cost category, from the venue to the honeymoon."),
    ("No double counting", "Items your hotel package already includes are not added again."),
    ("Honest numbers", "Model errors are shown, and nothing is invented where data is missing."),
    ("Budget check", "See at once whether you are within budget and by how much."),
])
