import pytest

import market
import planner
import predict
from costs import CATEGORIES, RATE_TABLE, TYPICAL

DATA = planner.load_data()
MODEL, INFO = predict.load()
OPTIONS = {"Wedding Package": "Budget", "Venue Type": "Hotel", "Wedding Duration": "Full-day",
           "Photographers": 1, "Drone Service": "No", "Pre-shoot": "No",
           "Same-day Guest Service": "No", "Album Pages": "20 and below"}


def run(**changes):
    return planner.estimate({**planner.default_plan(), **changes}, DATA, MODEL, INFO)


def test_rate_table_lookup_matches_the_file():
    assert market.photography_price(DATA.photo_grid, "Colombo", 100, OPTIONS) == 75000
    # 120 guests uses the next step up; counts outside the table are clamped
    assert market.grid_guests(DATA.photo_grid, 120) == 150
    assert market.grid_guests(DATA.photo_grid, 20) == 100
    assert market.grid_guests(DATA.photo_grid, 900) == 500
    assert DATA.photo_grid.index.is_unique


def test_rate_table_line_is_labelled():
    result = run(items={"photography": {"on": True, "package": "grid"}})
    assert any(x.source == RATE_TABLE for x in result.lines)


def test_typical_price_is_used_and_tested_against_the_model():
    result = run(price_source="typical")
    assert result.lines[0].source == TYPICAL
    assert result.total == pytest.approx(DATA.typical["price"] * 200)
    assert DATA.typical["mae"] > 0 and DATA.typical["model_mae"] > 0


def test_event_extras_are_their_own_category():
    result = run(price_source="quote", own_quote=1000, event_extras=5000)
    assert result.by_category["Event Extras"] == 5000
    assert result.total == 205000
    assert CATEGORIES[-1] == "Event Extras"


def test_capacity_warning():
    package = DATA.hotels[DATA.hotels.provider_name.str.startswith("Earl")].index[0]
    result = run(price_source="published", package_id=package, guests=900)
    assert any("up to 550" in w for w in result.warnings)
