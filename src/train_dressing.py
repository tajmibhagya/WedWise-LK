"""Train and test ensembles on the bridal outfit and make-up tables.

Both tables are marked Synthetic_Estimate. The scores show how well a model recovers the pattern
the table was generated with, not how well it predicts what shops charge.

Run with:  python src/train_dressing.py
"""
import json
import hashlib
import platform

import catboost
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from evaluation import TAUGHT_IN_LECTURES, regression_metrics
from features import ROOT

SEED = 42
FOLDS = 5
PRICE = "Price (LKR)"
OUT = ROOT / "reports" / "dressing_results.json"
SIMPLE = ["Median", "Linear Regression"]
TASKS = {
    "Bridal outfit": ("bridal_costume_prices.csv",
                      ["Bridal Style", "Outfit Type", "Outfit Colour", "Fabric", "Age Group",
                       "District", "Season", "Outfit Status", "Price Range"],
                      ["Outfit Type", "Outfit Status", "Price Range", "District", "Fabric"]),
    "Make-up": ("bridal_makeup_prices.csv",
                ["Bridal Package", "Makeup Artist Level", "Trial Makeup", "Home Service",
                  "District"], ["Bridal Package", "Makeup Artist Level"]),
}


def _one_hot_model(estimator, columns):
    return make_pipeline(ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), columns),
    ]), estimator)


def predict_fold(X, y, train, test):
    """Predictions of every model for one held-out fold. Prices are learned as logarithms."""
    log_y = np.log(y[train])
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
        X.iloc[train])
    A, B = codes.transform(X.iloc[train]), codes.transform(X.iloc[test])
    names = list(X.columns)
    cat = CatBoostRegressor(iterations=1500, depth=6, learning_rate=0.08, random_seed=SEED,
                            cat_features=names, verbose=False, allow_writing_files=False)
    light = LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=31,
                          min_child_samples=5, random_state=SEED, verbose=-1)
    forest = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    extra = _one_hot_model(ExtraTreesRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
                           names)
    linear = _one_hot_model(LinearRegression(), names)
    forest_pipeline = _one_hot_model(forest, names)
    dummy = DummyRegressor(strategy="median").fit(np.zeros((len(train), 1)), y[train])
    logs = {
        "Median": dummy.predict(np.zeros((len(test), 1))),
        "Linear Regression": linear.fit(X.iloc[train], log_y).predict(X.iloc[test]),
        "Random Forest": forest_pipeline.fit(X.iloc[train], log_y).predict(X.iloc[test]),
        "Extra Trees": extra.fit(X.iloc[train], log_y).predict(X.iloc[test]),
        "CatBoost": cat.fit(X.iloc[train], log_y).predict(X.iloc[test]),
        "LightGBM": light.fit(A, log_y, categorical_feature=list(range(len(names)))).predict(B),
    }
    predictions = {name: np.exp(values) for name, values in logs.items() if name != "Median"}
    predictions["Median"] = logs["Median"]
    predictions["Voting ensemble"] = np.mean(
        [predictions[n] for n in ("Random Forest", "CatBoost", "LightGBM")], axis=0)
    return predictions


def evaluate(file, features, group_by):
    data_path = ROOT / "data" / "reference" / file
    data = pd.read_csv(data_path)
    X, y = data[features].astype(str), data[PRICE].to_numpy(float)
    groups = data[group_by].astype(str).agg("|".join, axis=1).to_numpy()
    outer = list(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))
    names = ["Median", "Linear Regression", "Random Forest", "Extra Trees", "CatBoost",
             "LightGBM", "Voting ensemble"]
    predictions = {name: np.empty(len(y)) for name in names}
    selected_prediction = np.empty(len(y))
    outer_selection = []

    for train, test in outer:
        for name, values in predict_fold(X, y, train, test).items():
            predictions[name][test] = values

        inner = list(GroupKFold(min(FOLDS, np.unique(groups[train]).size), shuffle=True,
                                random_state=SEED).split(X.iloc[train], y[train], groups[train]))
        inner_predictions = {name: np.empty(len(train)) for name in names}
        for inner_train, inner_test in inner:
            fitted = predict_fold(X.iloc[train], y[train], inner_train, inner_test)
            for name, values in fitted.items():
                inner_predictions[name][inner_test] = values
        inner_scores = {
            name: float(np.mean([
                np.abs(y[train][groups[train] == group]
                       - inner_predictions[name][groups[train] == group]).mean()
                for group in np.unique(groups[train])
            ])) for name in names
        }
        selected = min(inner_scores, key=inner_scores.get)
        selected_prediction[test] = predictions[selected][test]
        outer_selection.append(selected)

    results = {name: regression_metrics(y, values) for name, values in predictions.items()}
    selected_inner = list(GroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))
    final_inner_predictions = {name: np.empty(len(y)) for name in names}
    for train, test in selected_inner:
        for name, values in predict_fold(X, y, train, test).items():
            final_inner_predictions[name][test] = values
    final_scores = {
        name: float(np.mean([
            np.abs(y[groups == group] - final_inner_predictions[name][groups == group]).mean()
            for group in np.unique(groups)
        ])) for name in names
    }
    best = min((name for name in names if name not in TAUGHT_IN_LECTURES), key=final_scores.get)
    info = {"rows": len(data), "seed": SEED, "folds": FOLDS,
            "features": features, "grouped": True,
            "group_columns": group_by, "split": "5-fold GroupKFold by price-template group",
            "best_ensemble": best, "inner_selection_scores": final_scores,
            "nested_selection": regression_metrics(y, selected_prediction),
            "outer_selected_models": outer_selection, "results": results,
            "synthetic_only": True,
            "dataset_file": str(data_path.relative_to(ROOT)),
            "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "record_origin": data["Record Origin"].value_counts().to_dict(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                         "catboost": catboost.__version__, "lightgbm": lightgbm.__version__}}
    predictions = pd.DataFrame({"record_id": data["ID"], "actual": y,
                                **predictions, "selected_prediction": selected_prediction})
    return info, predictions


def main():
    summary, prediction_tables = {}, []
    for task, setup in TASKS.items():
        info, predictions = evaluate(*setup)
        summary[task] = info
        prediction_tables.append(predictions.assign(task=task))
    OUT.write_text(json.dumps(summary, indent=2))
    pd.concat(prediction_tables, ignore_index=True).to_csv(
        ROOT / "reports" / "dressing_oof_predictions.csv", index=False)
    for task, info in summary.items():
        print(f"\n{task} ({info['rows']} rows)")
        print(pd.DataFrame(info["results"]).T.sort_values("MAE").round(4).to_string())


if __name__ == "__main__":
    main()
