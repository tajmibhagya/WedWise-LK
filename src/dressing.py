"""Bridal outfit and make-up estimates from the supplied price tables.

Both tables are marked Evaluated_Estimate, so this is a price lookup, not machine learning.
In the outfit table the price follows the outfit type, rent/buy/custom, price range, district and
fabric. Bridal style, colour, age group and season make no difference once those are fixed.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import ROOT

REFERENCE = ROOT / "data" / "reference"
PRICE = "Price (LKR)"
STATUS = {"Rental": "Rent", "Purchase": "Buy", "Custom-made": "Custom-made"}
RANGES = ["Budget", "Normal", "Premium", "Luxury"]
PACKAGES = ["Normal", "Premium", "Luxury"]  # the make-up table has no Budget package
ARTISTS = ["Beginner", "Professional", "Celebrity"]
STYLES = ["Kandyan", "Indian", "Western", "Muslim", "Modern"]
FABRICS = ["Satin", "Organza", "Lace", "Silk"]
KEY = ["Outfit Type", "Outfit Status", "Price Range"]


@dataclass
class Dressing:
    costume: pd.DataFrame
    makeup: pd.Series          # price indexed by package, artist, trial, home service, district
    published: pd.DataFrame    # prices seen on public pages, for comparison only
    weights: pd.Series         # log-price parts of the outfit table


def _design(frame):
    """One column per outfit/status/range combination, district and fabric."""
    combo = frame[KEY].agg("|".join, axis=1)
    return pd.concat([pd.get_dummies(combo), pd.get_dummies(frame["District"]),
                      pd.get_dummies(frame["Fabric"])], axis=1).astype(float)


def load():
    costume = pd.read_csv(REFERENCE / "bridal_costume_prices.csv")
    makeup = pd.read_csv(REFERENCE / "bridal_makeup_prices.csv").set_index(
        ["Bridal Package", "Makeup Artist Level", "Trial Makeup", "Home Service", "District"]
    )[PRICE].sort_index()
    design = _design(costume)
    solution = np.linalg.lstsq(design.to_numpy(), np.log(costume[PRICE]), rcond=None)[0]
    return Dressing(costume, makeup, pd.read_csv(REFERENCE / "bridal_published_prices.csv"),
                    pd.Series(solution, index=design.columns))


def outfit_types(data, style):
    """Outfits the table holds for a bridal style."""
    found = data.costume[data.costume["Bridal Style"] == style]["Outfit Type"]
    return list(found.unique())


def outfit_price(data, district, outfit, how, price_range, fabric):
    """Price rebuilt from the table's parts, rounded to LKR 500 like the table itself."""
    parts = [f"{outfit}|{STATUS[how]}|{price_range}", district, fabric]
    return float(round(np.exp(data.weights[parts].sum()) / 500) * 500)


def table_fit(data):
    """Mean and largest gap (%) between the rebuilt prices and the table's own rows."""
    rebuilt = np.exp(_design(data.costume).to_numpy() @ data.weights.to_numpy())
    gap = np.abs(rebuilt / data.costume[PRICE].to_numpy() - 1) * 100
    return float(gap.mean()), float(gap.max())


def makeup_price(data, district, package, artist, trial, home):
    key = (package, artist, "Yes" if trial else "No", "Yes" if home else "No", district)
    return float(data.makeup.loc[key])


def outfit_choice(state, level):
    """The outfit options saved in a plan item, with defaults for anything missing."""
    return {"style": state.get("style", "Kandyan"), "outfit": state.get("outfit", "Osariya"),
            "how": state.get("how", "Rental"), "range": state.get("range", level),
            "fabric": state.get("fabric", "Satin")}


def makeup_choice(state, level):
    return {"package": state.get("package", level if level in PACKAGES else "Normal"),
            "artist": state.get("artist", "Professional"), "trial": state.get("trial", False),
            "home": state.get("home", False)}
