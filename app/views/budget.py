import streamlit as st

import planner
import ui
from catalog import HOTEL

ui.banner("Estimated Budget", "Your costs by category, with the source of every figure.",
          "cake", "Your estimate")
if not st.session_state.submitted:
    ui.empty_state("estimate")
    st.stop()

plan = ui.plan()
estimate = ui.current_estimate()
_, info = ui.load_model()
data = ui.load_data()

st.write(f"**{plan['arrangement']}** · **{plan['level']}** level · {plan['district']} · "
         f"{plan['date']:%d %B %Y} · {plan['guests']} guests")

a, b, c, d = st.columns(4)
a.metric("Estimated total cost", ui.money(estimate.total))
b.metric("Cost per guest", ui.money(estimate.per_head))
c.metric("Budget remaining" if estimate.remaining >= 0 else "Over budget by",
         ui.money(abs(estimate.remaining)))
d.metric("Your budget", ui.money(estimate.budget))
ui.budget_meter(estimate)
ui.show_warnings(estimate)

a, b = st.columns(2)
if a.button("Edit my details", width="stretch"):
    st.switch_page("views/plan.py")
if b.button("View dashboard", type="primary", width="stretch"):
    st.switch_page("views/dashboard.py")

summary_tab, items_tab, price_tab = st.tabs([
    ":material/pie_chart: Summary", ":material/receipt_long: All items",
    ":material/psychology: Hotel price"])

with summary_tab:
    st.subheader("Category-wise expenses")
    ui.category_shares(estimate.by_category)

with items_tab:
    st.subheader("Detailed expense breakdown")
    table = estimate.breakdown
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"LKR": ui.lkr_column()})
    st.caption(f"Sources: {planner.costs.ML} ({info['chosen_model']}), {planner.costs.PUBLISHED} (dataset, not "
               f"verified), {planner.costs.CALCULATED} (arithmetic on your figures), "
               f"{planner.costs.USER} (your quote), {planner.costs.INCLUDED}, {planner.costs.TYPICAL} "
               f"(median of dataset prices), {planner.costs.RATE_TABLE} (photography and bridal price tables) and "
               f"{planner.costs.FORECAST} (trend).")
    st.download_button("Download this plan (CSV)", table.to_csv(index=False),
                       file_name="wedding plan.csv", mime="text/csv")

with price_tab:
    if plan["arrangement"] != HOTEL:
        st.info("A home wedding uses your own catering rate, so there is no hotel prediction.")

with price_tab:
    if plan["arrangement"] == HOTEL and plan["price_source"] == "known" and estimate.price_range:
        _, known_info = data.known
        result = known_info["results"][known_info["chosen_model"]]
        st.subheader(f"Machine learning: {plan['hotel']}")
        low, high = estimate.price_range
        st.metric(f"{known_info['chosen_model']} estimate per guest", ui.money(estimate.per_guest))
        st.write(f"Indicative historical-error band: **{ui.money(low)} to {ui.money(high)}**. "
             "This is not a calibrated prediction interval.")
        st.write(f"Model: {known_info['chosen_model']}. On held-out prices, MAPE was "
             f"**{result['MAPE_pct']:.1f}%**, and {result['within_20_pct']:.0f}% of test prices "
             f"were within 20% of the real price. "
                 f"Tested on {known_info['rows']} prices, so treat these figures with care.")

    if plan["arrangement"] == HOTEL and plan["price_source"] == "ml" and estimate.price_range:
        st.subheader("Unseen-hotel price estimate")
        low, high = estimate.price_range
        st.metric(f"{info['chosen_model']} estimate per guest", ui.money(estimate.per_guest))
        st.write(f"Indicative historical-error band: **{ui.money(low)} to {ui.money(high)}**. "
             f"The band uses the 80th percentile of row-level held-out errors "
             f"({ui.money(info['error_p80'])}); it is not a calibrated prediction interval.")
        if info["chosen_model"] == "Median":
            st.warning("The available data does not support reliable menu-based pricing. This uses "
                       "the overall median of published prices as a rough guide; get real quotes.")
        elif not info["beats_median_baseline"]:
            st.warning("This estimate is weak. For a hotel it has never seen, the model is less "
                       "accurate than simply using a typical published price. Treat it as a rough "
                       "guide and get real quotes.")
        if plan["use_level_menu"]:
            st.caption("A larger menu does not always give a higher prediction: the training data "
                       f"is small ({info['rows']} prices from {info['venues']} venues).")

    if plan["arrangement"] == HOTEL and plan["price_source"] in ("ml", "typical"):
        typical = data.typical
        model_view = planner.estimate({**plan, "price_source": "ml"}, data, *ui.load_model())
        st.subheader("Which price per guest should you trust?")
        a, b = st.columns(2)
        uses_features = info["chosen_model"] != "Median"
        a.metric(f"Selected model ({info['chosen_model']})", ui.money(model_view.per_guest),
             help=("Uses your district and menu." if uses_features else
                   "Uses the overall training-price median; district and menu do not change it."))
        a.caption(f"Average test error {ui.money(typical['model_mae'])} per guest.")
        b.metric("Typical recent price", ui.money(typical["price"]),
                 help="Same for every district and menu.")
        b.caption(f"Average test error {ui.money(typical['mae'])} per guest.")
        st.info("Is your hotel one of those in our data? Choose 'A hotel in our data' on the "
                "planning page for a more accurate price.")
        closer = ("The selected model" if typical["model_mae"] < typical["mae"]
                  else "The typical price")
        st.write(f"Both were tested on {typical['rows']} recent observed prices, each time without "
                 f"the hotel being priced. {closer} had the smaller error in that check. These "
                 "are small-sample comparisons; a quotation from the hotel is preferable.")
        other = "typical" if plan["price_source"] == "ml" else "ml"
        text = {"typical": "Use the typical recent price",
                "ml": "Use the machine learning estimate"}[other]
        if st.button(text, key="switch_source"):
            plan["price_source"] = other
            st.session_state.pop("w_price_source", None)
            st.rerun()

with price_tab:
    if estimate.explanation:
        st.subheader("What affected the hotel estimate")
        contributions, base = estimate.explanation
        st.write(f"The model starts from {ui.money(base)} per guest and each detail moves the "
                 "estimate up or down (SHAP values). These show how the model behaves, not proven "
                 "causes of price.")
        friendly = {"menu_year": "Price year", "price_basis": "All charges included",
                    "incl_couple_room": "Room for the couple", "min_guests": "Package minimum",
                    "rice_pasta_noodles": "Rice, pasta and noodles",
                    "fish_seafood": "Fish and seafood"}
        ui.bars(contributions.head(6).rename(
            lambda n: friendly.get(n, n.replace("_", " ").capitalize())),
            "Effect on price per guest (LKR)")
    elif plan["arrangement"] == HOTEL and plan["price_source"] == "ml":
        st.caption("This estimate is not driven by menu or district features, so there is no feature breakdown.")

