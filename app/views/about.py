import streamlit as st

import ui

data = ui.load_data()

ui.banner("About Us", "Helping Sri Lankan couples plan a beautiful day without losing track of the budget.",
          "ceremony", "Our story")
a, b = st.columns([3, 2])
with a:
    st.subheader("Your wedding, planned with confidence")
    st.write("A Sri Lankan wedding is full of joy, and full of decisions: the hotel or the home, "
             "the poruwa, the osariya, the photographs, the cake, the jewellery. Costs come from "
             "many places and are easy to lose track of.")
    st.write("WedWise LK brings them together. Tell us about your day, and see **one clear plan, "
             "one total and one budget check**, so you can spend on what matters most to you.")
b.image(ui.picture("poruwa"), width="stretch")

st.header("Why couples will love it")
ui.cards(f"<h4>{title}</h4><p>{text}</p>" for title, text in [
    ("Hotel or home", "Compare both ways of celebrating, side by side."),
    ("Made for Sri Lanka", f"Plan in rupees, for any of {len(data.coverage)} districts, from the "
                           "poruwa to the honeymoon."),
    ("See your budget at a glance", "Know at once if you are within budget and where the money goes."),
    ("Try different choices", "Change the guest count or package level and see how the cost moves."),
    ("Plan your jewellery", "Follow the gold price and see an estimate for your wedding date."),
    ("Nothing counted twice", "Items already in your hotel package are not added again."),
])

st.header("Start in minutes")
ui.cards(f'<div class="num">{n}</div><h4>{title}</h4><p>{text}</p>' for n, title, text in [
    ("1", "Tell us about your day", "Date, district, guests and the budget you have in mind."),
    ("2", "Add what you need", "Dressing, photography, decorations, cake, transport and more."),
    ("3", "Plan with a clear total", "Review your estimate and adjust it until it feels right."),
])
st.caption("Prices are estimates to help you plan. Ask each vendor for a quote before you book.")

column, _ = st.columns([1, 4])
if column.button("Start Planning", type="primary", width="stretch"):
    st.switch_page("views/plan.py")
