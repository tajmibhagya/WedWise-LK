"""Build the published venue-and-food price table (observed + evaluated rows).

Run with:  python data/scripts/build_venue_food.py
Writes data/published/wedwise_venue_food_prices.csv and venue_food_calibration.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

import venue_food_data as vf  # noqa: E402
from features import DISHES, load_training_data  # noqa: E402

OUT = ROOT / "data" / "published"
COLUMNS = ["record_id", "record_origin", "venue", "district", "menu_tier", "menu_year",
           "min_guests", *DISHES, "price_basis", "incl_couple_room", "price_per_person_lkr",
           "price_per_person_all_in_lkr", "source_url"]


def published_table():
    X, y, groups, raw = load_training_data()
    params = vf.calibrate(X, y, groups)
    evaluated = vf.generate(params)
    observed = X.assign(venue=groups, price_lkr=y, menu_tier=pd.NA,
                        source_url=raw["source_url"].to_numpy())
    table = pd.concat([observed.assign(record_origin="Observed"),
                       evaluated.assign(record_origin="Evaluated", source_url="")],
                      ignore_index=True)
    table["price_per_person_lkr"] = table.price_lkr
    table["price_per_person_all_in_lkr"] = vf.net_equivalent(
        table.price_lkr.to_numpy(), table.price_basis.to_numpy()).round(-1)
    table["record_id"] = [f"VF{i:05d}" for i in range(1, len(table) + 1)]
    return table[COLUMNS], params


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    table, params = published_table()
    table.to_csv(OUT / "wedwise_venue_food_prices.csv", index=False)
    (OUT / "venue_food_calibration.json").write_text(json.dumps(params, indent=2))
    print(table.record_origin.value_counts().to_string(), "\n", table.shape)
