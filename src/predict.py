"""Load the saved model and make one explained prediction."""
import json

import joblib
import pandas as pd

from features import DISHES, FEATURES, ROOT, prepare

MODEL_DIR = ROOT / "models"


def load():
    model = joblib.load(MODEL_DIR / "model.joblib")
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    return model, info


def build_row(info, district, year, dishes, couple_room):
    """Feature row for a net (all charges included) price per guest.

    Returns the row and a list of warnings the user should see.
    """
    warnings = []
    low, high = info["numeric_ranges"]["menu_year"]
    used_year = int(min(max(year, low), high))
    if used_year != year:
        warnings.append(f"The data covers {int(low)} to {int(high)}. The model uses {used_year} "
                        f"prices and does not forecast {year} price changes.")
    if district not in info["districts"]:
        warnings.append(f"There is no training data for {district}. This estimate does not "
                        "reflect local prices.")
    record = {
        "district": district,
        "price_basis": "net",
        "menu_year": str(used_year),
        "min_guests": info["numeric_medians"]["min_guests"],
        "incl_couple_room": "yes" if couple_room else "unknown",
        **{d: dishes[d] for d in DISHES},
    }
    return prepare(pd.DataFrame([record])), warnings


def predict_price(model, info, row):
    """Price and an indicative band from historical held-out errors, not an interval."""
    price = float(max(model.predict(row)[0], 0))
    band = info["error_p80"]
    return price, max(price - band, 0), price + band


def explain(model, row):
    """SHAP contribution (LKR) of each feature to this prediction, and the base value."""
    if not hasattr(model, "contributions") or _learns_log_price(model):
        return None  # log-price contributions do not add up to a price in rupees
    values = model.contributions(row)[0]
    contributions = pd.Series(values[:-1], index=FEATURES)
    return contributions.sort_values(key=abs, ascending=False), float(values[-1])


def _learns_log_price(model):
    members = getattr(model, "members", [model])
    return any(hasattr(m, "inner") for m in members)
