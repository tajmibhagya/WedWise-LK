import pandas as pd
import streamlit as st

import insights
import planner
import ui
from catalog import HOME, HOTEL, LEVELS

ui.banner("Dashboard", "See where the money goes and compare your options.", "venue",
          "Insights")

def my_budget():
    if not st.session_state.submitted:
        ui.empty_state("dashboard")
        return

    plan = ui.plan()
    data = ui.load_data()
    model, info = ui.load_model()
    estimate = ui.current_estimate()
    table = estimate.breakdown

    st.write(f"**{plan['arrangement']}** · **{plan['level']}** level · {plan['guests']} guests")
    a, b, c = st.columns(3)
    a.metric("Total estimated cost", ui.money(estimate.total))
    b.metric("Services and extras", ui.money(estimate.services_total),
             help="Everything except the reception package or home catering.")
    c.metric("Remaining budget" if estimate.remaining >= 0 else "Over budget by",
             ui.money(abs(estimate.remaining)))
    d, e = st.columns(2)
    d.metric("Cost per guest", ui.money(estimate.per_head))
    e.metric("Your budget", ui.money(estimate.budget))
    ui.show_warnings(estimate)

    if estimate.total <= 0:
        st.info("Every cost is zero. Add prices on the Plan Your Wedding page to see charts.")
        return

    ui.budget_meter(estimate)
    overview, guests_tab, arrangement_tab, level_tab = st.tabs([
        ":material/donut_large: Overview", ":material/groups: Guest numbers",
        ":material/compare_arrows: Home vs hotel", ":material/workspace_premium: Package levels"])

    with overview:
        totals = estimate.by_category
        a, b = st.columns(2)
        with a:
            st.subheader("Share of spending")
            ui.donut(totals)
        with b:
            st.subheader("Spending by category")
            ui.bars(totals[totals > 0])

        a, b = st.columns(2)
        with a:
            st.subheader("Budget against estimated cost")
            ui.bars(pd.Series({"Your budget": estimate.budget, "Estimated cost": estimate.total}),
                    color=ui.GOLD)
        with b:
            st.subheader("Highest-expense categories")
            top = totals[totals > 0].sort_values(ascending=False).head(3)
            ui.bars(top, color=ui.ROSE)
            largest = table.sort_values("LKR", ascending=False).head(5)
            st.dataframe(largest[["Item", "LKR", "Source"]], hide_index=True, width="stretch",
                         column_config={"LKR": ui.lkr_column()})

    with guests_tab:
        st.subheader("What if the number of guests changes?")
        counts = sorted({*range(50, 501, 50), plan["guests"]})
        costs = pd.DataFrame({"guests": counts, "total": [
            planner.estimate({**plan, "guests": n}, data, model, info).total for n in counts]})
        ui.guest_chart(costs, estimate.budget, plan["guests"])
        st.caption("Your other choices stay the same. The dashed line is your budget and the large "
                   "dot is your guest number.")

    with arrangement_tab:
        st.subheader("Home wedding compared with hotel wedding")
        both = planner.compare_arrangements(plan, data, model, info)
        if both[HOME].per_guest > 0 and both[HOTEL].per_guest > 0:
            ui.grouped_bars(pd.DataFrame({name: x.by_category for name, x in both.items()}))
            a, b = st.columns(2)
            a.metric("Hotel wedding total", ui.money(both[HOTEL].total))
            b.metric("Home wedding total", ui.money(both[HOME].total))
            st.caption("Both use the same services. Hotel package inclusions apply to the hotel side only.")
        else:
            st.info("The comparison needs both a hotel price and a home catering price. Enter the "
                    "missing one on the Plan Your Wedding page, under the comparison section.")

    with level_tab:
        st.subheader("Package level comparison")
        levels = planner.compare_levels(plan, data, model, info)
        per_guest = pd.DataFrame({
            "Model estimate": [levels[x].per_guest for x in LEVELS],
            "Published median": planner.published_bands(data)["median"].values,
        }, index=LEVELS)
        a, b = st.columns(2)
        with a:
            st.write("**Hotel price per guest**")
            ui.grouped_bars(per_guest, "LKR per guest")
        with b:
            st.write("**Hotel wedding total with your services (model)**")
            ui.bars(pd.Series({x: levels[x].total for x in LEVELS}))
        st.caption("The model does not always rise with the level, because it was trained on very few "
                   "prices. The published medians are sorted by price, so they rise by construction.")

    if st.button("Edit my plan"):
        st.switch_page("views/plan.py")


budget_tab, gold_prices, models, market_prices = st.tabs([
    ":material/account_balance_wallet: My budget", ":material/diamond: Gold prices",
    ":material/psychology: Model comparison", ":material/storefront: Market prices"])
with budget_tab:
    my_budget()
with gold_prices:
    insights.gold_tab(ui.plan()["date"])
with models:
    insights.models_tab()
with market_prices:
    insights.market_tab()
