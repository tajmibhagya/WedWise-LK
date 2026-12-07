from datetime import date

import pytest

import planner
import predict
from catalog import HOME, HOTEL, ITEMS, LEVELS
from costs import CATEGORIES, INCLUDED, ML

DATA = planner.load_data()
MODEL, INFO = predict.load()
TODAY = date(2026, 12, 6)


def make(**changes):
    return {**planner.default_plan(TODAY), **changes}


def run(plan):
    return planner.estimate(plan, DATA, MODEL, INFO)


def test_ml_price_times_guests_and_categories_add_up():
    result = run(make())
    assert result.lines[0].source == ML
    assert result.total == pytest.approx(result.per_guest * 200)
    assert result.by_category.sum() == pytest.approx(result.total)
    assert list(result.by_category.index) == list(CATEGORIES)


def test_package_inclusions_are_not_counted_twice():
    plan = make(price_source="quote", own_quote=10000,
                items={"poruwa": {"on": True, "price": 50000}})
    assert run(plan).total == 2_050_000
    plan["included"] = ["poruwa"]
    result = run(plan)
    assert result.total == 2_000_000
    assert any(x.source == INCLUDED for x in result.lines)
    # a home wedding has no package, so the item counts again
    assert run({**plan, "arrangement": HOME}).total == 50000


def test_home_and_hotel_costs_stay_separate():
    plan = make(price_source="quote", own_quote=10000, hotel_other=7000)
    plan["home"] = {**plan["home"], "catering": 3000, "tents": 100000}
    both = planner.compare_arrangements(plan, DATA, MODEL, INFO)
    assert both[HOTEL].total == 2_007_000
    assert both[HOME].total == 700_000


def test_per_guest_and_card_items():
    plan = make(price_source="quote", own_quote=0, items={
        "cake_box": {"on": True, "price": 100},
        "cards": {"on": True, "price": 50, "quantity": None},
        "music": {"on": False, "price": 999}})
    assert run(plan).total == 200 * 100 + 100 * 50


def test_services_total_excludes_the_hotel_package():
    plan = make(price_source="published", package_id=DATA.hotels.index[0],
                items={"honeymoon": {"on": True, "price": 80000}})
    assert run(plan).services_total == 80000


def test_selected_service_without_price_is_reported():
    result = run(make(items={"honeymoon": {"on": True, "price": 0}}))
    assert result.unpriced == ["Honeymoon"]


def test_level_menus_never_shrink_and_all_levels_predict():
    sizes = [sum(planner.level_menu(DATA, x).values()) for x in LEVELS]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    assert all(x.per_guest > 0 for x in
               planner.compare_levels(make(), DATA, MODEL, INFO).values())
    medians = planner.published_bands(DATA)["median"]
    assert medians.is_monotonic_increasing


def test_validation():
    assert planner.validate(make(), DATA, TODAY) == []
    bad = make(budget=0, date=date(2020, 1, 1), price_source="quote")
    assert len(planner.validate(bad, DATA, TODAY)) == 3
    assert planner.validate(make(arrangement=HOME), DATA, TODAY)
    assert planner.validate(make(need_video=True), DATA, TODAY)


def test_every_item_has_a_known_category():
    assert all(i.category in CATEGORIES for i in ITEMS)
    assert len({i.key for i in ITEMS}) == len(ITEMS)


def test_known_hotel_price_uses_the_selected_model():
    import known_venue
    data = planner.load_data()
    model, info = data.known
    assert info["chosen_model"] in info["results"]
    assert "nested_selection" in info
    for hotel in known_venue.hotels(info):
        plan = {**planner.default_plan(), "price_source": "known", "hotel": hotel}
        result = planner.estimate(plan, data, None, None)
        low, high = result.price_range
        assert low <= result.per_guest <= high
        assert 2000 < result.per_guest < 30000


def test_known_hotel_must_be_chosen():
    plan = {**planner.default_plan(), "price_source": "known"}
    assert any("Choose a hotel" in e for e in planner.validate(plan, planner.load_data()))


def test_combined_video_package_warns_about_double_photography():
    data = planner.load_data()
    combined = data.photos[(data.photos.video == "yes") & (data.photos.photographers > 0)].index[0]
    plan = planner.default_plan()
    plan.update(price_source="quote", own_quote=10000)
    plan["items"] = {"photography": {"on": True, "price": 50000},
                     "videography": {"on": True, "package": combined}}
    result = planner.estimate(plan, data, None, None)
    assert any("twice" in w for w in result.warnings)
