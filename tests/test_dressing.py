import json

import pandas as pd
import pytest

import dressing
import planner
from evaluation import regression_metrics
from features import ROOT


@pytest.fixture(scope="module")
def data():
    return planner.load_data()


def test_outfit_prices_match_the_table(data):
    mean_gap, worst_gap = dressing.table_fit(data.dressing)
    assert mean_gap < 0.5 and worst_gap < 2.5


def test_every_district_and_choice_has_a_price(data):
    d = data.dressing
    for district in data.coverage.district:
        for style in dressing.STYLES:
            for outfit in dressing.outfit_types(d, style):
                assert dressing.outfit_price(d, district, outfit, "Rental", "Normal", "Silk") > 0
        assert dressing.makeup_price(d, district, "Luxury", "Celebrity", True, True) > 0


def test_makeup_is_read_from_the_table(data):
    assert dressing.makeup_price(data.dressing, "Colombo", "Normal", "Beginner", False, False) \
        == 21000


def test_dressing_estimates_are_added_to_the_plan(data):
    plan = planner.default_plan()
    plan.update(price_source="quote", own_quote=10000, guests=100)
    plan["items"] = {"bridal_outfit": {"on": True, "source": "table", "how": "Purchase"},
                     "makeup": {"on": True, "source": "table"}}
    result = planner.estimate(plan, data, None, None)
    outfit = dressing.outfit_price(data.dressing, "Colombo", "Osariya", "Purchase", "Normal",
                                   "Satin")
    face = dressing.makeup_price(data.dressing, "Colombo", "Normal", "Professional", False, False)
    assert result.total == 1_000_000 + outfit + face
    assert any("synthetic" in w for w in result.warnings)


def test_synthetic_scores_match_grouped_oof_predictions():
    found = json.loads((ROOT / "reports" / "dressing_results.json").read_text())
    predictions = pd.read_csv(ROOT / "reports" / "dressing_oof_predictions.csv")
    for task_name, info in found.items():
        assert info["synthetic_only"]
        assert info["grouped"]
        assert "price-template group" in info["split"]
        assert info["best_ensemble"] not in ("Median", "Linear Regression")
        task = predictions[predictions.task == task_name]
        for name, expected in info["results"].items():
            measured = regression_metrics(task.actual, task[name])
            for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
                assert measured[metric] == pytest.approx(expected[metric])
        nested = regression_metrics(task.actual, task.selected_prediction)
        assert nested["MAE"] == pytest.approx(info["nested_selection"]["MAE"])
