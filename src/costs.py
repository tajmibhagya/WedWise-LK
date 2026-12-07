"""Transparent cost calculations. No machine learning here."""
from dataclasses import dataclass, replace
from datetime import date

import pandas as pd

CATEGORIES = (
    "Venue and Reception",
    "Bridal and Groom Expenses",
    "Ceremony and Decorations",
    "Photography and Entertainment",
    "Guests and Invitations",
    "Food and Wedding Cake",
    "After-Wedding Expenses",
    "Event Extras",
)

# Where each number comes from
PUBLISHED = "Published price"
ML = "Model estimate"
CALCULATED = "Calculated"
USER = "Your value"
FORECAST = "Gold price forecast"
RATE_TABLE = "Rate table estimate"
TYPICAL = "Typical recent price"
INCLUDED = "Included in package"

GRAMS_PER_PAWN = 8


@dataclass(frozen=True)
class Line:
    category: str
    item: str
    amount: float
    source: str
    note: str = ""
    key: str = ""  # set for items that a hotel package can include

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown category: {self.category}")
        if self.amount < 0:
            raise ValueError("amounts cannot be negative")


def gold_jewellery_cost(rate_per_pawn_24k, grams, karat, making_charges=0.0, stones=0.0):
    """Gold value = grams x (rate per 8 g pawn / 8) x (karat / 24), plus other charges."""
    if min(rate_per_pawn_24k, grams, making_charges, stones) < 0:
        raise ValueError("values cannot be negative")
    if not 0 < karat <= 24:
        raise ValueError("karat must be between 1 and 24")
    gold = grams * (rate_per_pawn_24k / GRAMS_PER_PAWN) * (karat / 24)
    return gold + making_charges + stones


def apply_inclusions(lines, included):
    """Zero the items already covered by the hotel package, so they are not counted twice."""
    return [replace(x, amount=0.0, source=INCLUDED, note="Covered by the hotel package")
            if x.key and x.key in included else x for x in lines]


def total(lines):
    return float(sum(x.amount for x in lines))


def by_category(lines):
    sums = {c: 0.0 for c in CATEGORIES}
    for x in lines:
        sums[x.category] += x.amount
    return pd.Series(sums, name="LKR")


def breakdown(lines):
    """Table of non-zero and package-included items, ordered by category."""
    rows = [x for x in lines if x.amount > 0 or x.source == INCLUDED]
    rows.sort(key=lambda x: CATEGORIES.index(x.category))
    return pd.DataFrame(
        [{"Category": x.category, "Item": x.item, "LKR": round(x.amount), "Source": x.source,
          "Note": x.note} for x in rows],
        columns=["Category", "Item", "LKR", "Source", "Note"])


def is_valid_on(valid_until, wedding_date: date) -> bool:
    """A package with no stated end date is kept (and flagged as undated in the app)."""
    if pd.isna(valid_until) or str(valid_until).strip() == "":
        return True
    return pd.Timestamp(valid_until).date() >= wedding_date
