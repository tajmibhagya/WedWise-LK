"""Turn a wedding plan (a plain dict) into costed lines. No user interface here.

Machine learning is used for one number only: the hotel price per guest.
"""
import copy
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

import costs
import dressing
import gold
import known_venue
import market
import predict
from catalog import HOME, HOME_SETUP, HOTEL, ITEM, ITEMS, LEVELS
from costs import CALCULATED, FORECAST, ML, PUBLISHED, RATE_TABLE, TYPICAL, USER, Line
from features import DISHES, ROOT

VENUE, ATTIRE, CEREMONY, PHOTO, GUESTS, FOOD, AFTER, EXTRAS = costs.CATEGORIES

# Menu size for each level: a quantile of the dish counts seen in the training data
LEVEL_QUANTILE = {"Budget": 0.0, "Normal": 0.5, "Premium": 0.75, "Luxury": 1.0}
# Published price bands use menus from this year on (older ones are historical)
BAND_FROM_YEAR = 2025


@dataclass
class Data:
    hotels: pd.DataFrame
    photos: pd.DataFrame
    addons: pd.DataFrame
    coverage: pd.DataFrame
    gold: pd.Series
    venues: pd.DataFrame
    photo_grid: pd.Series
    typical: dict
    known: tuple              # (ensemble, info) for hotels in the data
    dressing: dressing.Dressing


@dataclass
class Estimate:
    lines: list
    guests: int
    budget: float
    per_guest: float          # hotel price per guest, or home catering per guest
    price_range: tuple        # (low, high) for an ML price, else None
    explanation: tuple        # (SHAP contributions, base value) for an ML price, else None
    warnings: list
    unpriced: list            # selected services that have no price yet
    services_total: float     # everything except the hotel package or home set-up and catering

    @property
    def total(self):
        return costs.total(self.lines)

    @property
    def remaining(self):
        return self.budget - self.total

    @property
    def per_head(self):
        return self.total / self.guests

    @property
    def by_category(self):
        return costs.by_category(self.lines)

    @property
    def breakdown(self):
        return costs.breakdown(self.lines)


def load_data():
    clean = ROOT / "data" / "cleaned"
    hotels = pd.read_csv(clean / "hotel_per_person_clean.csv").set_index("record_id", drop=False)
    photos = pd.read_csv(clean / "photography_clean.csv").set_index("record_id", drop=False)
    return Data(hotels, photos, pd.read_csv(ROOT / "data" / "raw" / "addon_charges_raw.csv"),
                pd.read_csv(clean / "district_coverage.csv"), gold.load(), market.venues(),
                market.photography_grid(), market.typical_price(), known_venue.load(),
                dressing.load())


def level_menu(data, level):
    """Dish counts for a package level, taken from the spread of real menus."""
    quantiles = data.hotels[DISHES].quantile(LEVEL_QUANTILE[level])
    return {d: int(round(quantiles[d])) for d in DISHES}


def default_plan(today=None):
    today = today or date.today()
    return {
        "arrangement": HOTEL, "level": "Normal", "district": "Colombo",
        "date": today + timedelta(days=180), "guests": 200, "budget": 3_000_000,
        "price_source": "ml", "hotel": None, "use_level_menu": True, "dishes": {}, "couple_room": True,
        "own_quote": 0, "package_id": None, "extra_pct": 0.0, "included": [], "addons": {},
        "hotel_other": 0, "event_extras": 0,
        "home": {"catering": 0, **{k: 0 for k in HOME_SETUP}},
        "menu_style": "Sri Lankan rice and curry", "menu_notes": "", "venue_notes": "",
        "decor_style": "Traditional", "need_photo": False, "need_video": False,
        "items": {},
        "jewellery": "Not needed", "jewellery_rental": 0, "gold_source": "forecast", "gold_rate": 0, "grams": 16.0,
        "karat": 22, "making": 0, "stones": 0,
    }


def package_inclusions(row):
    return [k for k in ["poruwa", "decor", "music", "photography", "traditional_group"]
            if row.get(f"incl_{k}") == "yes"]


def package_addons(data, package_id):
    """Published extra charges of the hotel that offers this package."""
    row = data.hotels.loc[package_id]
    match = data.addons.source_id == row.source_id
    if "Galadari" in row.provider_name:
        match |= data.addons.provider_name == "Galadari Hotel"
    return data.addons[match]


def charges_extra(data, hotel):
    """True when the hotel's published prices may not include service charge and taxes."""
    return (known_venue.hotel_rows(data.hotels, hotel).price_basis != "net").any()


def _known_hotel(plan, data, warnings):
    """Price per guest and range for a chosen hotel, with warnings about its records."""
    model, info = data.known
    hotel, guests = plan["hotel"], plan["guests"]
    rows = known_venue.hotel_rows(data.hotels, hotel)
    dishes = None if plan["use_level_menu"] else {d: plan["dishes"].get(d, 0) for d in DISHES}
    row = known_venue.build_row(data.hotels, hotel, dishes, LEVEL_QUANTILE[plan["level"]],
                                plan["couple_room"])
    year = row.menu_year.iloc[0]
    if pd.isna(year):
        warnings.append(f"{hotel} does not date its prices.")
    elif year < plan["date"].year:
        warnings.append(f"The latest prices held for {hotel} are from {int(year)}. The estimate "
                        f"does not forecast {plan['date'].year} price changes.")
    if rows[DISHES].isna().all().all():
        warnings.append(f"{hotel} has no menu details in the data, so the package level and menu "
                        "do not change its price.")
    district = rows.district.dropna()
    if not district.empty and district.iloc[0] != plan["district"]:
        warnings.append(f"{hotel} is in {district.iloc[0]}, not {plan['district']}.")
    capacity = market.capacity_of(data.venues, hotel)
    if capacity and guests > capacity:
        warnings.append(f"{hotel} lists room for up to {capacity} guests.")
    minimum = row.min_guests.iloc[0]
    if not pd.isna(minimum) and guests < minimum:
        warnings.append(f"{hotel} usually needs at least {int(minimum)} guests.")
    return known_venue.predict_price(model, info, row)


def _hotel_lines(plan, data, model, info, warnings):
    guests = plan["guests"]
    source, lines, price_range, explanation, per_guest = plan["price_source"], [], None, None, 0.0
    label = f"Reception package ({guests} guests)"

    if source == "ml":
        dishes = (level_menu(data, plan["level"]) if plan["use_level_menu"]
                  else {d: plan["dishes"].get(d, 0) for d in DISHES})
        row, notes = predict.build_row(info, plan["district"], plan["date"].year, dishes,
                                       plan["couple_room"])
        warnings.extend(notes)
        per_guest, low, high = predict.predict_price(model, info, row)
        price_range, explanation = (low, high), predict.explain(model, row)
        lines.append(Line(VENUE, label, per_guest * guests, ML,
                          f"LKR {per_guest:,.0f} per guest"))
    elif source == "known" and plan["hotel"] in known_venue.hotels(data.known[1]):
        per_guest, low, high = _known_hotel(plan, data, warnings)
        price_range = (low, high)
        lines.append(Line(VENUE, f"{plan['hotel']} ({guests} guests)", per_guest * guests, ML,
                          f"LKR {per_guest:,.0f} per guest"))
        if charges_extra(data, plan["hotel"]):
            pct = plan["extra_pct"]
            if pct == 0:
                warnings.append("This hotel's prices may not include service charge or taxes. "
                                "Ask the hotel and enter the percentage.")
            lines.append(Line(VENUE, "Service charge and taxes", per_guest * guests * pct / 100,
                              CALCULATED, f"{pct}% of the package"))
    elif source == "published" and plan["package_id"] in data.hotels.index:
        chosen = data.hotels.loc[plan["package_id"]]
        per_guest = float(chosen.price_lkr)
        lines.append(Line(VENUE, f"{chosen.package_name} ({guests} guests)", per_guest * guests,
                          PUBLISHED, chosen.provider_name))
        if pd.isna(chosen.valid_until):
            warnings.append("The package page does not say how long the price is valid.")
        elif not costs.is_valid_on(chosen.valid_until, plan["date"]):
            warnings.append(f"This published price expired on {chosen.valid_until}. "
                            "Use it for reference only.")
        capacity = market.capacity_of(data.venues, chosen.provider_name)
        if capacity and guests > capacity:
            warnings.append(f"{chosen.provider_name} lists room for up to {capacity} guests.")
        if not pd.isna(chosen.min_guests) and guests < chosen.min_guests:
            warnings.append(f"This package needs at least {int(chosen.min_guests)} guests. "
                            "The hotel may charge for the minimum.")
        if chosen.price_basis != "net":
            pct = plan["extra_pct"]
            if pct == 0:
                warnings.append("This published price may not include service charge or taxes. "
                                "Ask the hotel and enter the percentage.")
            lines.append(Line(VENUE, "Service charge and taxes", per_guest * guests * pct / 100,
                              CALCULATED, f"{pct}% of the package"))
        offered = package_addons(data, plan["package_id"])
        for index, quantity in plan["addons"].items():
            if index in offered.index and quantity:
                extra = offered.loc[index]
                category = CEREMONY if "Traditional group" in extra.charge else VENUE
                lines.append(Line(category, extra.charge, float(extra.price_lkr * quantity),
                                  PUBLISHED, extra.provider_name))
    elif source == "typical":
        typical = data.typical
        per_guest = typical["price"]
        price_range = (max(per_guest - typical["p80"], 0), per_guest + typical["p80"])
        lines.append(Line(VENUE, label, per_guest * guests, TYPICAL,
                          f"LKR {per_guest:,.0f} per guest, across {typical['venues']} venues"))
        warnings.append("The typical price is the same in every district and for every menu.")
    elif source == "quote":
        per_guest = float(plan["own_quote"])
        lines.append(Line(VENUE, label, per_guest * guests, USER,
                          f"LKR {per_guest:,.0f} per guest"))
    else:
        warnings.append("No hotel package is chosen, so the reception price is missing.")

    lines.append(Line(VENUE, "Other hall or hotel charges", plan["hotel_other"], USER))
    return lines, per_guest, price_range, explanation


def _home_lines(plan):
    guests, home = plan["guests"], plan["home"]
    lines = [Line(FOOD, f"Catering ({guests} guests)", home["catering"] * guests, CALCULATED,
                  f"LKR {home['catering']:,.0f} per guest, your rate")]
    lines += [Line(VENUE, label, home[key], USER) for key, label in HOME_SETUP.items()]
    return lines


def gold_rate(plan, data):
    """24K price per pawn for the plan, with its source label and a short note."""
    if plan["gold_source"] == "own":
        return float(plan["gold_rate"]), CALCULATED, "From your jeweller's rate and charges"
    outlook = gold.forecast(data.gold, plan["date"])
    if plan["gold_source"] == "latest":
        return (outlook["latest"], CALCULATED,
                f"24K rate of {outlook['latest_date']}: LKR {outlook['latest']:,.0f} per pawn")
    return (outlook["price"], FORECAST,
            f"Forecast 24K rate for {plan['date']}: LKR {outlook['price']:,.0f} per pawn")


def grid_options(plan, state):
    """Photography options for the rate table, with defaults taken from the plan."""
    level = plan["level"] if plan["level"] != "Luxury" else "Premium"
    return {"Wedding Package": level,
            "Venue Type": "Hotel" if plan["arrangement"] == HOTEL else "Home",
            "Wedding Duration": "Full-day", "Photographers": 2, "Drone Service": "No",
            "Pre-shoot": "No", "Same-day Guest Service": "No", "Album Pages": "40",
            **state.get("grid", {})}


def _service_lines(plan, data):
    """Lines for the selected services, and the names of those still without a price."""
    guests, lines, unpriced = plan["guests"], [], []
    for item in ITEMS:
        state = plan["items"].get(item.key)
        if not state or not state.get("on"):
            continue
        price = state.get("price", 0)
        label, source, note, amount = item.label, USER, "", price
        if item.costume:
            label = f"{item.label} ({state.get('how', 'Rental').lower()})"
        if item.key == "bridal_outfit" and state.get("source") == "table":
            c = dressing.outfit_choice(state, plan["level"])
            amount = dressing.outfit_price(data.dressing, plan["district"], c["outfit"], c["how"],
                                           c["range"], c["fabric"])
            label = f"Bridal outfit: {c['style']} {c['outfit'].lower()} ({c['how'].lower()})"
            source, note = RATE_TABLE, f"{c['range']} range, {c['fabric'].lower()}"
        elif item.key == "makeup" and state.get("source") == "table":
            c = dressing.makeup_choice(state, plan["level"])
            amount = dressing.makeup_price(data.dressing, plan["district"], c["package"],
                                           c["artist"], c["trial"], c["home"])
            extras = [n for n, on in [("trial", c["trial"]), ("home service", c["home"])] if on]
            source, label = RATE_TABLE, f"Bridal make-up ({c['package']} package)"
            note = ", ".join([f"{c['artist']} artist", *extras])
        elif item.key in ("photography", "videography") \
                and state.get("package") in data.photos.index:
            package = data.photos.loc[state["package"]]
            kind = {"listed": "Listed price", "offer": "Offer price, may end soon",
                    "starting": "Starting price, the final price can be higher"}
            label = f"{item.label}: {package.provider_name}, {package.package_name}"
            source, note = PUBLISHED, kind[package.price_type]
            amount = float(package.price_lkr)
        elif item.key == "photography" and state.get("package") == "grid":
            options = grid_options(plan, state)
            source = RATE_TABLE
            label = f"Photography ({options['Wedding Duration'].lower()}, rate table)"
            note = f"{options['Wedding Package']} level, {options['Photographers']} photographer(s)"
            amount = market.photography_price(data.photo_grid, plan["district"], guests, options)
        elif item.unit == "guest":
            label = f"{item.label} ({guests} guests)"
            source, note, amount = CALCULATED, f"LKR {price:,.0f} per guest, your rate", \
                price * guests
        elif item.unit == "card":
            quantity = state.get("quantity")
            quantity = guests // 2 if quantity is None else quantity
            label = f"{item.label} ({quantity} cards)"
            source, note, amount = CALCULATED, f"LKR {price:,.0f} per card, your rate", \
                price * quantity
        if amount <= 0:
            unpriced.append(item.label)
        lines.append(Line(item.category, label, float(amount), source, note, key=item.inclusion))

    if plan["jewellery"] == "Gold (calculate)":
        rate, source, note = gold_rate(plan, data)
        value = costs.gold_jewellery_cost(rate, plan["grams"], plan["karat"], plan["making"],
                                          plan["stones"])
        if rate <= 0:
            unpriced.append("Gold jewellery (gold rate)")
        lines.append(Line(ATTIRE, f"Gold jewellery ({plan['grams']:g} g, {plan['karat']}K)",
                          value, source, note))
    elif plan["jewellery"] == "Rental or imitation":
        if plan["jewellery_rental"] <= 0:
            unpriced.append("Jewellery rental")
        lines.append(Line(ATTIRE, "Jewellery rental or imitation set", plan["jewellery_rental"],
                          USER))
    return lines, unpriced


def estimate(plan, data, model, info):
    warnings, price_range, explanation = [], None, None
    services, unpriced = _service_lines(plan, data)
    if plan["arrangement"] == HOTEL:
        lines, per_guest, price_range, explanation = _hotel_lines(plan, data, model, info,
                                                                  warnings)
        included = set(plan["included"])
        # A paid hotel add-on for the traditional group replaces the separate service
        if any("Traditional group" in x.item for x in lines):
            included.add("traditional_group")
        services = costs.apply_inclusions(services, included)
        unpriced = [n for n in unpriced
                    if not any(i.label == n and i.inclusion in included for i in ITEMS)]
    else:
        lines, per_guest = _home_lines(plan), float(plan["home"]["catering"])
        if per_guest == 0:
            warnings.append("No home catering price is entered, so the total is far too low.")
    if plan["jewellery"] == "Gold (calculate)" and plan["gold_source"] == "forecast":
        outlook = gold.forecast(data.gold, plan["date"])
        warnings.append(f"The gold price is a forecast. In past tests 80% of errors were within "
                        f"{outlook['error']:.0%}, so check the rate again before you buy.")
    photo, video = (plan["items"].get(k, {}) for k in ("photography", "videography"))
    if photo.get("on") and video.get("on") and video.get("package") in data.photos.index:
        chosen = data.photos.loc[video["package"]]
        if chosen.photographers > 0:
            warnings.append(f"{chosen.provider_name}'s {chosen.package_name} package also covers "
                            "photography, so you may be counting photography twice.")
    if any(plan["items"].get(k, {}).get("on") and plan["items"][k].get("source") == "table"
           for k in ("bridal_outfit", "makeup")):
        warnings.append("Bridal outfit and make-up estimates are evaluated estimates from a price table "
                        "built with a pricing rule, not shop quotes. Confirm them with your salon.")
    # Paid on top of any package, for both arrangements
    services.append(Line(EXTRAS, "Event extras", float(plan["event_extras"]), USER))
    return Estimate(lines + services, plan["guests"], float(plan["budget"]), per_guest,
                    price_range, explanation, warnings, unpriced, costs.total(services))


def validate(plan, data, today=None):
    """Problems that stop the form from being submitted."""
    today = today or date.today()
    errors = []
    if plan["date"] is None or plan["date"] < today:
        errors.append("Choose a wedding date that is today or later.")
    if not 10 <= plan["guests"] <= 2000:
        errors.append("Number of guests must be between 10 and 2,000.")
    if plan["budget"] <= 0:
        errors.append("Enter your total available budget.")
    if plan["arrangement"] == HOTEL:
        if plan["price_source"] == "published" and plan["package_id"] not in data.hotels.index:
            errors.append("Choose a published hotel package, or use another price source.")
        if plan["price_source"] == "quote" and plan["own_quote"] <= 0:
            errors.append("Enter the hotel's quoted price per guest.")
        if (plan["price_source"] == "known"
                and plan["hotel"] not in known_venue.hotels(data.known[1])):
            errors.append("Choose a hotel, or use another price source.")
        if (plan["price_source"] in ("ml", "known") and not plan["use_level_menu"]
                and not any(plan["dishes"].values())):
            errors.append("Enter at least one dish for your menu.")
    elif plan["home"]["catering"] <= 0:
        errors.append("Enter the catering price per guest for your home wedding.")
    for need, key, name in [("need_photo", "photography", "photography"),
                            ("need_video", "videography", "videography")]:
        state = plan["items"].get(key, {})
        priced = (state.get("price", 0) > 0 or state.get("package") in data.photos.index
                  or state.get("package") == "grid")
        covered = (plan["arrangement"] == HOTEL and ITEM[key].inclusion in plan["included"])
        if plan[need] and not priced and not covered:
            errors.append(f"You asked for {name}: choose a package or enter your quote.")
    if plan["jewellery"] == "Gold (calculate)":
        if plan["grams"] <= 0:
            errors.append("For gold jewellery, enter the weight.")
        if plan["gold_source"] == "own" and plan["gold_rate"] <= 0:
            errors.append("Enter your jeweller's gold rate, or choose another rate source.")
    if plan["jewellery"] == "Rental or imitation" and plan["jewellery_rental"] <= 0:
        errors.append("Enter the jewellery rental price.")
    return errors


def compare_arrangements(plan, data, model, info):
    """The same plan costed as a hotel wedding and as a home wedding."""
    return {a: estimate({**plan, "arrangement": a}, data, model, info) for a in [HOTEL, HOME]}


def compare_levels(plan, data, model, info):
    """Hotel total for each level's menu, using the model; other costs unchanged."""
    out = {}
    for level in LEVELS:
        variant = copy.deepcopy(plan)
        source = "known" if plan["price_source"] == "known" else "ml"
        variant.update(arrangement=HOTEL, price_source=source, use_level_menu=True, level=level)
        out[level] = estimate(variant, data, model, info)
    return out


def published_bands(data):
    """Quarters of recent published per-guest prices, cheapest first, one per level."""
    year = pd.to_numeric(data.hotels.menu_year.astype("string").str.split("-").str[0],
                         errors="coerce")
    prices = data.hotels.price_lkr[year.isna() | (year >= BAND_FROM_YEAR)]
    quarter = pd.qcut(prices.rank(method="first"), 4, labels=LEVELS)
    table = prices.groupby(quarter, observed=True).agg(["min", "median", "max", "count"])
    return table.reindex(LEVELS)
