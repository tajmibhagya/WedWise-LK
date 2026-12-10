"""Evaluated venue-and-food price data, calibrated on the observed hotel prices.

Only about 47 hotel prices could be collected from public pages (11 hotels). That is too few to
train an ensemble, so this module builds a larger table of EVALUATED prices: each row is
produced by a documented pricing rule whose numbers are estimated from the observed rows. The
evaluated rows are not quotes. They name no real hotel (venues are "Evaluated venue 001" and so
on), so no price is attributed to a business that never published it.

The rule, for one menu at one venue, is

    log(price) = level + venue effect
                 + menu_slope * log(dishes / reference dishes)     (a bigger menu costs more)
                 + year_slope * (menu year - 2026)                 (prices rise year by year)
                 + district effect + noise

`level`, the two slopes, the venue spread, the district effects and the noise are all estimated
from observed rows. They are re-estimated without a hotel whenever that hotel is being tested
(see train.py), so a tested hotel never shapes the data the model is trained on.

Run with:  python data/scripts/build_venue_food.py
"""
import numpy as np
import pandas as pd

from features import DISHES

PLUS_CHARGES_FACTOR = 1.21   # Earl's Regency prints both: 9,500 net = 7,850 plus charges
REFERENCE_YEAR = 2026
DISTRICT_SHRINK = 2.0        # district effects are pulled toward zero as if 2 hotels agreed
MENU_LADDER = {              # dishes per course, lowest to highest tier, from observed menus
    "appetizers": (1, 5), "salads": (3, 6), "soups": (1, 2), "rice_pasta_noodles": (2, 4),
    "meat_dishes": (2, 3), "fish_seafood": (1, 2), "vegetables": (2, 6), "desserts": (4, 10),
}
DISTRICT_WEIGHTS = {            # share of evaluated venues, by how many wedding venues each has
    "Colombo": 18, "Gampaha": 10, "Kalutara": 7, "Kandy": 9, "Galle": 7, "Matara": 4,
    "Nuwara Eliya": 4, "Kurunegala": 4, "Negombo": 0, "Hambantota": 3, "Jaffna": 4,
    "Batticaloa": 2, "Trincomalee": 3, "Anuradhapura": 3, "Ratnapura": 3, "Kegalle": 2,
    "Badulla": 3, "Matale": 3, "Puttalam": 2, "Monaragala": 1, "Polonnaruwa": 2,
    "Ampara": 1, "Vavuniya": 1, "Mannar": 1, "Kilinochchi": 1, "Mullaitivu": 1,
}
YEARS = (2024, 2025, 2026)


def net_equivalent(price, basis):
    """Observed price on a plus-charges basis, restated on the all-in (net) basis."""
    return price * np.where(basis == "plus_charges", PLUS_CHARGES_FACTOR, 1.0)


def calibrate(X, y, groups):
    """Estimate the pricing rule from observed rows (prepared features, price, hotel)."""
    net = net_equivalent(y, X.price_basis.to_numpy())
    frame = pd.DataFrame({"hotel": groups, "log": np.log(net), "year": X.menu_year.to_numpy(),
                          "dishes": X[DISHES].sum(axis=1, min_count=len(DISHES)).to_numpy(),
                          "district": X.district.to_numpy()})
    known_year = frame.dropna(subset=["year"])
    # Slopes use differences inside each hotel, so a hotel's overall price level cancels out.
    within = frame.assign(log=frame.log - frame.groupby("hotel").log.transform("mean"))
    menu = within.dropna(subset=["dishes"])
    menu = menu[menu.groupby("hotel").dishes.transform("nunique") > 1]
    log_dishes = np.log(menu.dishes)
    menu_slope = _slope(log_dishes - log_dishes.groupby(menu.hotel).transform("mean"), menu.log)
    yearly = known_year.assign(log=known_year.log - known_year.groupby("hotel").log.transform("mean"))
    yearly = yearly[yearly.groupby("hotel").year.transform("nunique") > 1]
    year_slope = _slope(yearly.year - yearly.groupby("hotel").year.transform("mean"), yearly.log)

    # What is left is each hotel's level and its district.
    adjusted = frame.log - year_slope * (frame.year.fillna(REFERENCE_YEAR) - REFERENCE_YEAR)
    ref_dishes = float(np.nanmedian(frame.dishes))
    has_menu = frame.dishes.notna()
    adjusted = adjusted - np.where(has_menu, menu_slope * np.log(frame.dishes / ref_dishes), 0.0)
    hotel_level = adjusted.groupby(frame.hotel).mean()
    hotel_district = frame.groupby("hotel").district.first()
    level = float(hotel_level.mean())
    venue_sd = float(hotel_level.std(ddof=1))
    residual = (adjusted - frame.hotel.map(hotel_level)).to_numpy()
    counts = frame.groupby("hotel").size()
    noise_sd = float(np.sqrt((residual ** 2).sum() / max(len(frame) - len(counts), 1)))

    district = {}
    for name, hotels in hotel_district.groupby(hotel_district):
        deviations = (hotel_level[hotels.index] - level)
        district[name] = float(deviations.sum() / (len(deviations) + DISTRICT_SHRINK))
    district_sd = float(np.std(list(district.values()), ddof=1)) if len(district) > 1 else 0.0
    # The venue spread already contains the district spread, so keep only what is left over.
    venue_sd = float(np.sqrt(max(venue_sd ** 2 - district_sd ** 2, (0.5 * venue_sd) ** 2)))
    return {"level": level, "venue_sd": venue_sd, "noise_sd": noise_sd,
            "menu_slope": float(menu_slope), "year_slope": float(year_slope),
            "reference_dishes": ref_dishes, "district": district, "district_sd": district_sd,
            "observed_rows": int(len(frame)), "observed_hotels": int(len(counts))}


def _slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / (x ** 2).sum()) if len(x) and (x ** 2).sum() > 0 else 0.0


def generate(params, venues=1000, seed=3720):
    """Evaluated rows in the same prepared form the models use, plus identifying columns."""
    rng = np.random.default_rng(seed)
    names = [d for d, w in DISTRICT_WEIGHTS.items() if w > 0]
    weights = np.array([DISTRICT_WEIGHTS[d] for d in names], float)
    weights /= weights.sum()
    # A district with no observed hotel gets one random effect, shared by all its venues.
    effects = {d: params["district"].get(d, float(np.clip(rng.normal(0, params["district_sd"]),
                                                          -0.15, 0.15))) for d in names}
    rows = []
    for number in range(1, venues + 1):
        district = str(rng.choice(names, p=weights))
        venue_level = (params["level"] + effects[district]
                       + float(np.clip(rng.normal(0, params["venue_sd"]), -2 * params["venue_sd"],
                                       2 * params["venue_sd"])))
        basis = str(rng.choice(["net", "plus_charges"], p=[0.7, 0.3]))
        room = str(rng.choice(["yes", "unknown"], p=[0.6, 0.4]))
        minimum = float(rng.choice([50, 100, 150, 200], p=[0.25, 0.4, 0.25, 0.1]))
        tiers = int(rng.integers(3, 7))
        ladder = np.sort(rng.uniform(0, 1, tiers))
        ladder[0], ladder[-1] = ladder[0] * 0.3, 0.7 + 0.3 * ladder[-1]
        for tier, share in enumerate(ladder, 1):
            menu = {}
            for dish, (low, high) in MENU_LADDER.items():
                menu[dish] = float(np.clip(round(low + share * (high - low)
                                                 + rng.normal(0, 0.4)), low, high))
            dishes = sum(menu.values())
            noise = float(np.clip(rng.normal(0, params["noise_sd"]), -2 * params["noise_sd"],
                                  2 * params["noise_sd"]))
            for year in YEARS:
                log_price = (venue_level
                             + params["menu_slope"] * np.log(dishes / params["reference_dishes"])
                             + params["year_slope"] * (year - REFERENCE_YEAR) + noise
                             + rng.normal(0, params["noise_sd"] / 4))
                net = float(np.exp(log_price))
                shown = net / PLUS_CHARGES_FACTOR if basis == "plus_charges" else net
                rows.append({"venue": f"Evaluated venue {number:03d}", "district": district,
                             "menu_tier": tier, "menu_year": float(year), "min_guests": minimum,
                             **menu, "price_basis": basis, "incl_couple_room": room,
                             "price_lkr": float(round(shown / 50) * 50)})
    return pd.DataFrame(rows)
