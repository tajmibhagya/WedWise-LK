"""Feature preparation shared by training and the application."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "cleaned" / "hotel_per_person_clean.csv"

TARGET = "price_lkr"
GROUP = "provider_name"  # used only to split data, never as a feature
DISHES = ["appetizers", "salads", "soups", "rice_pasta_noodles",
          "meat_dishes", "fish_seafood", "vegetables", "desserts"]
NUMERIC = ["menu_year", "min_guests"] + DISHES
CATEGORICAL = ["district", "price_basis", "incl_couple_room"]
FEATURES = NUMERIC + CATEGORICAL


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature table. Missing numbers stay missing."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        # "2026-2027" -> 2026
        values = df[col].astype("string").str.split("-").str[0]
        out[col] = pd.to_numeric(values, errors="coerce").astype(float)
    for col in CATEGORICAL:
        out[col] = df[col].astype("string").fillna("unknown").astype(object)
    return out[FEATURES]


def load_training_data(path: Path = DATA_FILE):
    df = pd.read_csv(path)
    df = df[df[TARGET].notna()].reset_index(drop=True)
    return prepare(df), df[TARGET].astype(float).to_numpy(), df[GROUP].to_numpy(), df
