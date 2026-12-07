"""Reference data added after the training set: venue list, package list, photography grid,
and the "typical recent price". These sources do not train the hotel price model.
"""
import json

import numpy as np
import pandas as pd

from features import ROOT, load_training_data

REFERENCE = ROOT / "data" / "reference"
RECENT_FROM_YEAR = 2025
GRID_PRICE = "Total Price (LKR)"
GRID_OPTIONS = ["Wedding Package", "District", "Venue Type", "Guest Count", "Wedding Duration",
                "Photographers", "Drone Service", "Pre-shoot", "Same-day Guest Service",
                "Album Pages"]


# ---------------------------------------------------------------- venues and packages
def venues():
    return pd.read_csv(REFERENCE / "hotel_master_25_districts.csv")


def packages():
    return pd.read_csv(REFERENCE / "real_hotel_wedding_packages.csv")


def coverage():
    return pd.read_csv(REFERENCE / "district_coverage_report.csv")


def capacity_of(venue_table, provider):
    """Published capacity of a hotel in the training data, or None."""
    for row in venue_table.dropna(subset=["Venue_Capacity"]).itertuples():
        if provider.startswith(row.Hotel_Name):
            return int(row.Venue_Capacity)
    return None


# ---------------------------------------------------------------- typical hotel price
def _recent(raw):
    year = pd.to_numeric(raw.menu_year.astype("string").str[:4], errors="coerce")
    return (year.isna() | (year >= RECENT_FROM_YEAR)).to_numpy(bool)


def _venue_balanced_median(prices, venue_names):
    """Median of each venue's median, so a venue with many menus counts once."""
    return float(pd.Series(prices).groupby(venue_names).median().median())


def typical_price():
    """Typical recent price per guest, with errors from leave-one-venue-out testing.

    The CatBoost errors on the same rows are returned for a like-for-like comparison.
    """
    _, y, groups, raw = load_training_data()
    recent = _recent(raw)
    errors = []
    for venue in np.unique(groups):
        train = recent & (groups != venue)
        guess = _venue_balanced_median(y[train], groups[train])
        errors.extend(np.abs(y[recent & (groups == venue)] - guess))
    saved = pd.read_csv(ROOT / "reports" / "out_of_fold_predictions.csv")
    if not np.allclose(saved.actual, y):
        raise ValueError("reports are out of date; run src/train.py")
    chosen_model = json.loads((ROOT / "models" / "model_info.json").read_text())["chosen_model"]
    return {"price": _venue_balanced_median(y[recent], groups[recent]),
            "mae": float(np.mean(errors)), "p80": float(np.quantile(errors, 0.8)),
            "catboost_mae": float(np.abs(saved.CatBoost - saved.actual)[recent].mean()),
            "model_name": chosen_model,
            "model_mae": float(np.abs(saved[chosen_model] - saved.actual)[recent].mean()),
            "rows": int(recent.sum()), "venues": len(np.unique(groups[recent]))}


# ---------------------------------------------------------------- photography price grid
def photography_grid():
    """One price for every combination of options, indexed for exact lookup."""
    grid = pd.read_csv(REFERENCE / "photography_price_grid.csv.gz")
    return grid.set_index(GRID_OPTIONS)[GRID_PRICE].sort_index()


def grid_guests(grid, guests):
    """The grid's guest step used for this many guests (next one up, within its range)."""
    steps = grid.index.levels[GRID_OPTIONS.index("Guest Count")]
    return int(next((s for s in steps if s >= guests), steps[-1]))


def photography_price(grid, district, guests, options):
    key = {**options, "District": district, "Guest Count": grid_guests(grid, guests)}
    return float(grid.loc[tuple(key[name] for name in GRID_OPTIONS)])
