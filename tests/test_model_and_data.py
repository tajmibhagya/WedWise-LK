import pandas as pd
import pytest

import known_venue
import predict
from evaluation import TAUGHT_IN_LECTURES, regression_metrics, select_final
from features import DISHES, FEATURES, GROUP, load_training_data


def test_training_data_is_usable():
    X, y, groups, raw = load_training_data()
    assert len(y) == len(X) == len(groups) > 0
    assert (y > 0).all()
    assert raw.record_id.is_unique
    assert GROUP not in FEATURES and "price_lkr" not in FEATURES
    assert len(y) == 47 and len(set(groups)) == 11
    assert (y.min(), pd.Series(y).median(), y.max()) == (3200, 9800, 19900)


def test_final_model_is_never_one_taught_in_the_lectures():
    chosen, info = select_final({"Median": 1.0, "Random Forest": 2.0, "CatBoost": 4.0,
                                 "LightGBM": 3.0})
    assert chosen == "LightGBM"
    assert info["eligible"] == ["LightGBM", "CatBoost"]
    for _, saved in (predict.load(), known_venue.load()):
        assert saved["chosen_model"] not in TAUGHT_IN_LECTURES


def test_saved_model_predicts_and_explains():
    model, info = predict.load()
    dishes = {d: int(info["numeric_medians"][d]) for d in DISHES}
    row, warnings = predict.build_row(info, "Colombo", 2026, dishes, True)
    price, low, high = predict.predict_price(model, info, row)
    assert 0 <= low <= price <= high
    assert warnings == []
    explanation = predict.explain(model, row)
    if explanation is not None:
        contributions, base = explanation
        assert abs(base + contributions.sum() - model.predict(row)[0]) < 1


def test_warnings_for_unknown_district_and_future_year():
    _, info = predict.load()
    dishes = {d: 2 for d in DISHES}
    row, warnings = predict.build_row(info, "Jaffna", 2030, dishes, False)
    assert len(warnings) == 2
    assert row.menu_year.iloc[0] == info["numeric_ranges"]["menu_year"][1]


def test_report_metrics_match_saved_model_info():
    model, info = predict.load()
    table = pd.read_csv(predict.MODEL_DIR.parent / "reports" / "metrics.csv", index_col="model")
    for name, row in info["results"].items():
        assert abs(table.loc[name, "MAE"] - row["MAE"]) < 0.01
    oof = pd.read_csv(predict.MODEL_DIR.parent / "reports" / "out_of_fold_predictions.csv")
    for name, row in info["results"].items():
        measured = regression_metrics(oof.actual, oof[name])
        for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
            assert measured[metric] == pytest.approx(row[metric])


def test_known_hotel_saved_metrics_match_outer_predictions():
    _, info = known_venue.load()
    oof = pd.read_csv(known_venue.MODEL_DIR.parent / "reports" / "known_venue_predictions.csv")
    for name, row in info["results"].items():
        measured = regression_metrics(oof.actual, oof[name])
        for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
            assert measured[metric] == pytest.approx(row[metric])
    selected = regression_metrics(oof.actual, oof.selected_prediction)
    assert selected["MAE"] == pytest.approx(info["nested_selection"]["MAE"])
