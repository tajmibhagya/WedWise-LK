from datetime import date, timedelta

import pytest

import gold
import planner
import predict
from costs import FORECAST

SERIES = gold.load()
LAST = SERIES.index[-1].date()


def test_prices_are_per_pawn_and_in_date_order():
    assert SERIES.index.is_monotonic_increasing and SERIES.index.is_unique
    # 4 Dec 2026: LKR 1,238,895.4925 per troy ounce
    assert SERIES.loc["2026-12-04"] == pytest.approx(1238895.4925 * 8 / 31.1034768)


def test_forecast_on_the_last_date_is_the_latest_price():
    result = gold.forecast(SERIES, LAST)
    assert result["price"] == result["latest"] == result["low"] == result["high"]


def test_future_forecast_has_a_range_and_flags_untested_dates():
    result = gold.forecast(SERIES, LAST + timedelta(days=180))
    assert result["low"] < result["price"] < result["high"]
    assert not result["beyond_tested"]
    assert gold.forecast(SERIES, LAST + timedelta(days=900))["beyond_tested"]


def test_backtest_does_not_see_the_future():
    cut = SERIES[:"2025-06-30"]
    changed = SERIES.copy()
    changed["2025-07-01":] *= 3
    when = date(2026, 1, 1)
    assert gold.forecast(changed[:"2025-06-30"], when) == gold.forecast(cut, when)


def test_plan_uses_the_chosen_gold_rate():
    data = planner.load_data()
    model, info = predict.load()
    plan = {**planner.default_plan(LAST), "price_source": "quote", "jewellery": "Gold (calculate)",
            "grams": 8.0, "karat": 24}
    result = planner.estimate(plan, data, model, info)
    assert result.total == pytest.approx(gold.forecast(data.gold, plan["date"])["price"])
    assert next(x for x in result.lines if x.item.startswith("Gold")).source == FORECAST
    plan.update(gold_source="own", gold_rate=100000)
    assert planner.estimate(plan, data, model, info).total == 100000
