from datetime import date

import pandas as pd
import streamlit as st

import known_venue
import planner
import ui
from catalog import ARRANGEMENTS, BRANCH, HOME_SETUP, HOTEL, INCLUSIONS, ITEM, LEVELS
from features import DISHES

data = ui.load_data()
new = ui.draft()
DISH_NAMES = {"rice_pasta_noodles": "Rice, pasta and noodles", "meat_dishes": "Meat dishes",
              "fish_seafood": "Fish and seafood"}
SOURCES = {"known": "A hotel in our data (more accurate)",
           "ml": "Any other hotel (rough guide)", "typical": "Typical recent price",
           "published": "A published package",
           "quote": "My own quote"}

ui.banner("Plan Your Wedding", "Work through the five steps in any order, then press Submit and "
          "Estimate. The total below updates as you type.", "hero", "Your plan")
live = st.container()
basics, food, style, media, more_tab = st.tabs([
    ":material/favorite: 1 · Basics", ":material/restaurant: 2 · Food & venue",
    ":material/diamond: 3 · Dress & jewellery", ":material/photo_camera: 4 · Photo & décor",
    ":material/redeem: 5 · More services"])

with basics:
    st.subheader("The two big choices")
    a, b = st.columns(2)
    with a:
        new["arrangement"] = ui.field(st.radio, "Wedding arrangement (where)", "arrangement",
                                      new["arrangement"], options=ARRANGEMENTS, horizontal=True)
    with b:
        new["level"] = ui.field(st.radio, "Wedding package level (how grand)", "level",
                                new["level"], options=LEVELS, horizontal=True)
    hotel = new["arrangement"] == HOTEL

    st.subheader("Date, place, guests and budget")
    a, b, c, d = st.columns(4)
    districts = sorted(data.coverage.district)
    with a:
        new["district"] = ui.field(st.selectbox, "District", "district", new["district"],
                                   options=districts)
    with b:
        new["date"] = ui.field(st.date_input, "Wedding date", "date",
                               max(new["date"], date.today()), min_value=date.today())
    with c:
        new["guests"] = int(ui.field(st.number_input, "Number of guests", "guests", new["guests"],
                                     min_value=10, max_value=2000, step=10))
    with d:
        new["budget"] = ui.amount("Total available budget (LKR)", "budget", new["budget"],
                                  step=100_000)

with food:
    st.subheader("Food and menu")
    new["menu_style"] = ui.field(
        st.selectbox, "Preferred cuisine", "menu_style", new["menu_style"],
        options=["Sri Lankan rice and curry", "International buffet", "Mixed", "Vegetarian",
                 "Halal"])
    st.caption("Cuisine is kept with your plan. It does not change any price, because the data "
               "has no price for it.")

    if hotel:
        new["price_source"] = ui.field(
            st.radio, "Where should the hotel price per guest come from?", "price_source",
            new["price_source"], options=list(SOURCES), format_func=SOURCES.get, horizontal=True)
        if new["price_source"] == "known":
            _, known_info = data.known
            names = known_venue.hotels(known_info)
            new["hotel"] = ui.field(st.selectbox, "Hotel", "hotel", new["hotel"],
                                    options=names, index=None, placeholder="Choose a hotel")
            st.caption(f"An ensemble model ({known_info['chosen_model']}) that learned each "
                       "hotel's own prices. Only these hotels have enough prices.")
            if new["hotel"]:
                st.caption(f"Average test error at {new['hotel']}: "
                           f"{ui.money(known_info['venues'][new['hotel']]['mae'])} per guest, from "
                           f"{known_info['venues'][new['hotel']]['rows']} prices.")
                if planner.charges_extra(data, new["hotel"]):
                    new["extra_pct"] = float(ui.field(
                        st.number_input, "Service charge and taxes to add (%)", "known_pct",
                        float(new["extra_pct"]), min_value=0.0, max_value=50.0, step=0.5))
            new["use_level_menu"] = ui.field(
                st.checkbox, f"Use this hotel's typical {new['level']} menu", "use_known_menu",
                new["use_level_menu"])
            if not new["use_level_menu"]:
                columns = st.columns(4)
                for i, dish in enumerate(DISHES):
                    with columns[i % 4]:
                        new["dishes"][dish] = int(ui.field(
                            st.number_input, DISH_NAMES.get(dish, dish.capitalize()),
                            f"known_dish_{dish}", new["dishes"].get(dish, 0), min_value=0,
                            max_value=20))
        elif new["price_source"] == "ml":
            suggested = planner.level_menu(data, new["level"])
            new["use_level_menu"] = ui.field(
                st.checkbox, f"Use the suggested {new['level']} menu", "use_level_menu",
                new["use_level_menu"])
            if new["use_level_menu"]:
                st.write(" · ".join(f"{DISH_NAMES.get(k, k.capitalize())}: **{v}**"
                                    for k, v in suggested.items()))
            else:
                columns = st.columns(4)
                for i, dish in enumerate(DISHES):
                    with columns[i % 4]:
                        new["dishes"][dish] = int(ui.field(
                            st.number_input, DISH_NAMES.get(dish, dish.capitalize()),
                            f"dish_{dish}", new["dishes"].get(dish, suggested[dish]),
                            min_value=0, max_value=20))
        elif new["price_source"] == "typical":
            typical = data.typical
            st.metric("Typical price per guest", ui.money(typical["price"]))
            st.caption(f"Median across {typical['venues']} venues, each counted once. In testing its "
                       f"average error was {ui.money(typical['mae'])}, against "
                       f"{ui.money(typical['catboost_mae'])} for the machine learning model on the "
                       "same prices. It ignores your menu and district.")
        elif new["price_source"] == "published":
            a, b = st.columns(2)
            expired = a.checkbox("Show packages that expire before my date", key="w_show_expired")
            local = b.checkbox(f"Only hotels in {new['district']}", key="w_only_district")
            options = data.hotels
            if local:
                options = options[options.district == new["district"]]
            if not expired:
                options = options[options.valid_until.map(
                    lambda v: planner.costs.is_valid_on(v, new["date"]))]
            if options.empty:
                st.warning("No published package matches. Change the filters or use another source.")
                new["package_id"] = None
            else:
                def label(i):
                    r = data.hotels.loc[i]
                    year = "" if pd.isna(r.menu_year) else f" {r.menu_year}"
                    where = "district not stated" if pd.isna(r.district) else r.district
                    return (f"{r.provider_name} ({where}) · {r.package_name}{year} · "
                            f"{ui.money(r.price_lkr)}")

                ids = list(options.index)
                if st.session_state.get("w_package") not in ids:
                    st.session_state.pop("w_package", None)
                new["package_id"] = ui.field(
                    st.selectbox, "Package", "package",
                    new["package_id"] if new["package_id"] in ids else ids[0],
                    options=ids, format_func=label)
                chosen = data.hotels.loc[new["package_id"]]
                st.caption(f"Charges as published: {chosen.tax_wording}. Not verified. "
                           f"[Source page]({chosen.source_url}), collected {chosen.collection_date}.")
                if chosen.price_basis != "net":
                    new["extra_pct"] = float(ui.field(
                        st.number_input, "Service charge and taxes (%) quoted by the hotel",
                        "extra_pct", float(new["extra_pct"]), min_value=0.0, max_value=60.0,
                        step=0.5))
                addons = {}
                offered = planner.package_addons(data, new["package_id"])
                if not offered.empty:
                    st.write("**Published extra charges for this hotel**")
                for i, extra in offered.iterrows():
                    text = (f"{extra.charge}: {ui.money(extra.price_lkr)} "
                            f"({extra.unit.replace('_', ' ')}, tax basis: {extra.basis})")
                    saved = new["addons"].get(i, 0)
                    if extra.unit == "per_event":
                        addons[i] = int(ui.field(st.checkbox, text, f"addon_{i}", bool(saved)))
                    else:
                        addons[i] = ui.amount(text, f"addon_{i}", saved, step=1)
                new["addons"] = addons
        else:
            new["own_quote"] = ui.amount("Quoted price per guest, all charges included (LKR)",
                                         "own_quote", new["own_quote"], step=500)
    else:
        new["home"]["catering"] = ui.amount("Catering price per guest (LKR)", "home_catering",
                                            new["home"]["catering"], step=250)

    def home_setup(target):
        columns = st.columns(3)
        for i, (key, text) in enumerate(HOME_SETUP.items()):
            with columns[i % 3]:
                target["home"][key] = ui.amount(text, f"home_{key}", target["home"][key])


    if hotel:
        # What a published package lists as included is never counted again
        new["included"] = []
        if new["price_source"] == "published" and new["package_id"] is not None:
            new["included"] = planner.package_inclusions(data.hotels.loc[new["package_id"]])
        if new["included"]:
            st.caption("This package already includes: "
                       + ", ".join(INCLUSIONS[k] for k in new["included"])
                       + ". These are not counted again.")
        new["hotel_other"] = ui.amount("Other hall or hotel charges (LKR)", "hotel_other",
                                       new["hotel_other"])
    else:
        st.write("Enter the quotes you have. No price data has been collected for home weddings.")
        home_setup(new)

with style:
    st.subheader("The bride")
    for key in ["bridal_outfit", "makeup"]:
        with st.container(border=True):
            ui.service_item(ITEM[key], new)

    st.subheader("The groom")
    st.caption("We have no price data for groom's outfits, so enter your own quote.")
    ui.service_item(ITEM["groom_outfit"], new)

    st.subheader("Jewellery")
    ui.jewellery_inputs(new)

with media:
    st.subheader("Photography and videography")
    a, b = st.columns(2)
    with a:
        new["need_photo"] = ui.field(st.checkbox, "I need photography", "need_photo",
                                     new["items"].get("photography", {})
                                     .get("on", new["need_photo"]))
    with b:
        new["need_video"] = ui.field(st.checkbox, "I need videography", "need_video",
                                     new["items"].get("videography", {})
                                     .get("on", new["need_video"]))
    for need, key in [("need_photo", "photography"), ("need_video", "videography")]:
        if hotel and key == "photography" and "photography" in new["included"]:
            new["items"][key] = {**new["items"].get(key, {}), "on": new[need]}
            if new[need]:
                st.success("Photography is included in your hotel package, so nothing is added.")
        elif new[need]:
            with st.container(border=True):
                st.write(f"**{ITEM[key].label}**")
                ui.service_item(ITEM[key], new, force=True)
        elif key in new["items"]:
            new["items"][key]["on"] = False

    st.subheader("Decorations")
    new["decor_style"] = ui.field(
        st.selectbox, "Decoration style", "decor_style", new["decor_style"],
        options=["Traditional", "Modern", "Floral", "Rustic garden", "Minimal"])
    for key in ["decor", "flowers", "poruwa"]:
        ui.service_item(ITEM[key], new)

with more_tab:
    st.subheader("Other wedding services")
    shown = {"bridal_outfit", "makeup", "groom_outfit", "photography", "videography", "decor", "flowers",
             "poruwa"}
    for branch_key in ["dress", "jewellery", "catering", "cake", "ceremony", "invitation",
                       "transport", "honeymoon"]:
        items = [i for i in ITEM.values() if i.branch == branch_key and i.key not in shown]
        chosen_count = sum(new["items"].get(i.key, {}).get("on", False) for i in items)
        title = BRANCH[branch_key].name + (f" ({chosen_count} selected)" if chosen_count else "")
        with st.expander(title):
            for item in items:
                ui.service_item(item, new)

    if not hotel:
        st.caption("For the comparison on the dashboard, the hotel side uses your hotel settings "
                   "(the model estimate unless you changed it).")
    else:
        with st.expander("Compare with a home wedding (optional)"):
            st.write("Enter home quotes to see the comparison on the dashboard.")
            new["home"]["catering"] = ui.amount("Home catering price per guest (LKR)",
                                                "home_catering", new["home"]["catering"], step=250)
            home_setup(new)

    st.subheader("Event extras")
    new["event_extras"] = ui.amount(
        "Anything else for the event, such as fireworks or a surprise item (LKR)", "event_extras",
        new["event_extras"], step=10000)


preview = planner.estimate(new, data, *ui.load_model())
with live:
    a, b, c = st.columns(3)
    a.metric("Live total", ui.money(preview.total))
    b.metric("Live cost per guest", ui.money(preview.per_head))
    c.metric("Left in budget" if preview.remaining >= 0 else "Over budget",
             ui.money(abs(preview.remaining)))
    ui.budget_meter(preview)

st.divider()
if st.button("Submit and Estimate", type="primary", width="stretch"):
    errors = planner.validate(new, data)
    if errors:
        for text in errors:
            st.error(text)
    else:
        st.toast("Plan saved. Here is your estimate.", icon="💍")
        st.session_state.plan = new
        st.session_state.submitted = True
        st.switch_page("views/budget.py")
