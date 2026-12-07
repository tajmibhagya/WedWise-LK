"""Price per guest for a hotel the model has never seen: a stricter, wider comparison.

  outer test   GroupKFold, 5 folds, grouped by hotel (a tested hotel is never trained on)
  inner loop   grouped folds on the training hotels choose hyperparameters, the feature set and
               whether to learn the logarithm of the price
  preprocessing is fitted inside each training fold

Hotel name only splits the data. Package tier is not a feature: it was assigned from the price.
Nothing is removed from the test folds and missing values are not filled with assumed facts.

Run with:  python src/evaluate_unseen.py      (reads data, writes reports/unseen_hotels*.{json,csv})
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from evaluation import regression_metrics, select_final
from features import DATA_FILE, DISHES, ROOT, TARGET, prepare

SEED = 42
REPORT_DIR = ROOT / "reports"
CATEGORIES = ["district", "price_basis", "incl_couple_room", "venue_type"]
FEATURE_SETS = {
    "current": ["menu_year", "min_guests", *DISHES, "district", "price_basis", "incl_couple_room"],
    "extended": ["menu_year", "min_guests", *DISHES, "menu_items", "dessert_included",
                 "seafood_included", "district", "price_basis", "incl_couple_room", "venue_type"],
    "compact": ["menu_year", "menu_items", "district", "price_basis"],
}


def load_rows(add_reference=False):
    """The cleaned per-guest prices, optionally with the reference rows marked ML eligible
    for hotels that are not already included."""
    data = pd.read_csv(ROOT / "data" / "cleaned" / "hotel_per_person_clean.csv")
    data = data[data[TARGET].notna()]
    if add_reference:
        ref = pd.read_csv(ROOT / "data" / "reference" / "real_hotel_wedding_packages.csv")
        have = data.provider_name.str.lower()
        known = ref.Hotel_Name.map(lambda n: have.str.startswith(n.lower()).any())
        new = ref[(ref.ML_Eligible == "Yes") & ref.Price_Per_Person_LKR.notna() & ~known]
        extra = pd.DataFrame({
            "provider_name": new.Hotel_Name, "district": new.District, "venue_type": "hotel",
            TARGET: new.Price_Per_Person_LKR,
            "price_basis": np.where(new.Tax_Status == "Net price", "net", "unknown"),
            "min_guests": new.Minimum_Guests})
        data = pd.concat([data, extra], ignore_index=True)
    return data.reset_index(drop=True)


def features(data):
    """All candidate features. Unrecorded values stay missing or 'unknown'."""
    out = prepare(data.reindex(columns=sorted(set(data.columns) | set(DISHES))))
    dishes = out[DISHES]
    out["menu_items"] = dishes.sum(axis=1, min_count=1)  # total of the recorded sections
    for name, column in [("dessert_included", "desserts"), ("seafood_included", "fish_seafood")]:
        out[name] = np.where(out[column].isna(), np.nan, (out[column] > 0).astype(float))
    out["venue_type"] = data.venue_type.fillna("unknown").astype(object)
    return out


def _sklearn(estimator, columns):
    cats = [c for c in columns if c in CATEGORIES]
    nums = [c for c in columns if c not in CATEGORIES]
    return Pipeline([("prep", ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
         nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])), ("model", estimator)])


def fit_predict(name, params, train_x, train_y, test_x):
    """Fit one model with one setting on the training rows and predict the test rows."""
    settings = dict(params)
    columns = FEATURE_SETS[settings.pop("features", "current")]
    use_log = settings.pop("log", False)
    X, Z = train_x[columns], test_x[columns]
    y = np.log(train_y) if use_log else train_y
    cats = [c for c in columns if c in CATEGORIES]
    if name == "CatBoost":
        model = CatBoostRegressor(loss_function="MAE", random_seed=SEED, verbose=False,
                                  allow_writing_files=False, thread_count=2, **settings)
        predicted = model.fit(X, y, cat_features=cats).predict(Z)
    elif name == "LightGBM":
        levels = {c: sorted(X[c].unique()) for c in cats}  # learned from training rows only

        def encode(frame):
            encoded = frame.copy()
            for column in cats:
                values = encoded[column]
                encoded[column] = pd.Categorical(
                    values.where(values.isin(levels[column])), categories=levels[column])
            return encoded

        model = LGBMRegressor(objective="mae", random_state=SEED, verbose=-1, n_jobs=1, **settings)
        predicted = model.fit(encode(X), y).predict(encode(Z))
    else:
        estimator = {
            "Median": lambda: DummyRegressor(strategy="median"),
            "Linear Regression": LinearRegression,
            "Random Forest": lambda: RandomForestRegressor(random_state=SEED, **settings),
            "Gradient Boosting": lambda: GradientBoostingRegressor(
                loss="absolute_error", random_state=SEED, **settings),
        }[name]()
        predicted = _sklearn(estimator, columns).fit(X, y).predict(Z)
    return np.exp(predicted) if use_log else predicted


CHOICES = {"features": list(FEATURE_SETS), "log": [False, True]}
GRIDS = {
    "Median": {},
    "Linear Regression": CHOICES,
    "Random Forest": {**CHOICES, "n_estimators": [150], "max_depth": [2, 4, None],
                      "min_samples_leaf": [1, 3]},
    "Gradient Boosting": {**CHOICES, "n_estimators": [50, 150], "max_depth": [1, 2],
                          "learning_rate": [0.05]},
    "CatBoost": {**CHOICES, "depth": [2, 4], "iterations": [150, 400], "learning_rate": [0.05]},
    "LightGBM": {**CHOICES, "num_leaves": [3, 7], "n_estimators": [50, 200],
                 "min_child_samples": [3], "learning_rate": [0.05]},
}
VOTERS = ["Random Forest", "CatBoost", "LightGBM"]
NAMES = [*GRIDS, "Voting ensemble"]


def tune(name, X, y, groups):
    """Setting with the lowest mean held-out-hotel MAE on training hotels only."""
    candidates = list(ParameterGrid(GRIDS[name])) if GRIDS[name] else [{}]
    folds = list(GroupKFold(min(4, np.unique(groups).size), shuffle=True,
                            random_state=SEED).split(X, y, groups))
    errors, candidate_predictions, candidate_unit_errors = [], [], []
    for params in candidates:
        predicted = np.zeros(len(y))
        for train, test in folds:
            predicted[test] = fit_predict(name, params, X.iloc[train], y[train], X.iloc[test])
        venue_errors = [np.abs(y[groups == venue] - predicted[groups == venue]).mean()
                        for venue in np.unique(groups)]
        errors.append(float(np.mean(venue_errors)))
        candidate_predictions.append(predicted)
        candidate_unit_errors.append(venue_errors)
    best = int(np.argmin(errors))
    return candidates[best], errors[best], candidate_predictions[best], candidate_unit_errors[best]


def mean_hotel_mae(actual, predicted, groups):
    return float(np.mean([
        np.abs(actual[groups == hotel] - predicted[groups == hotel]).mean()
        for hotel in np.unique(groups)
    ]))


def summarize_folds(actual, predicted, folds):
    per_fold = [regression_metrics(actual[test], predicted[test]) for test in folds]
    pooled = regression_metrics(actual, predicted)
    result = {}
    for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
        values = [row[metric] for row in per_fold if row[metric] is not None]
        result[f"mean_{metric}"] = float(np.mean(values)) if values else None
        result[f"std_{metric}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        result[f"pooled_{metric}"] = pooled[metric]
    result["pooled_mape_n"] = pooled["mape_n"]
    result["pooled_zero_target_count"] = pooled["zero_target_count"]
    return result


def select_family(X, y, groups):
    """Choose the lowest mean hotel MAE among models not taught in the lectures."""
    chosen_params, scores, predictions, unit_scores = {}, {}, {}, {}
    for name in GRIDS:
        chosen_params[name], scores[name], predictions[name], unit_scores[name] = tune(
            name, X, y, groups)
    predictions["Voting ensemble"] = np.mean([predictions[name] for name in VOTERS], axis=0)
    scores["Voting ensemble"] = mean_hotel_mae(y, predictions["Voting ensemble"], groups)
    unit_scores["Voting ensemble"] = [
        np.abs(y[groups == hotel] - predictions["Voting ensemble"][groups == hotel]).mean()
        for hotel in np.unique(groups)
    ]
    chosen, rule = select_final(scores)
    return chosen_params, scores, predictions, chosen, rule


def evaluate(data, splitter):
    X, y = features(data), data[TARGET].astype(float).to_numpy()
    groups = data.provider_name.to_numpy()
    predicted = {n: np.zeros(len(y)) for n in NAMES}
    selected_prediction = np.zeros(len(y))
    folds, chosen = [], []
    for train, test in splitter.split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
        picked, selection_scores, inner_predictions, selected, selection_rule = select_family(
            X.iloc[train], y[train], groups[train])
        for name in GRIDS:
            predicted[name][test] = fit_predict(name, picked[name], X.iloc[train], y[train],
                                                X.iloc[test])
        predicted["Voting ensemble"][test] = np.mean([predicted[n][test] for n in VOTERS], axis=0)
        selected_prediction[test] = predicted[selected][test]
        folds.append(test)
        chosen.append({"model": selected, "hotels": sorted(set(groups[test])),
                   "selection": selection_rule})
    results = {}
    for name in NAMES:
        results[name] = summarize_folds(y, predicted[name], folds)
    fold_hotels = [sorted(set(groups[t])) for t in folds]
    selection = {
        **summarize_folds(y, selected_prediction, folds),
        "selected_by_outer_fold": chosen,
        "mean_held_out_hotel_MAE": mean_hotel_mae(y, selected_prediction, groups),
    }
    table = pd.DataFrame({"hotel": groups, "actual": y, **predicted,
                          "selected_prediction": selected_prediction})
    return results, fold_hotels, table, selection


def diagnose(data):
    """Facts about the data that limit how well any model can do."""
    X, y = features(data), data[TARGET].astype(float)
    hotel = data.provider_name
    between = ((y.groupby(hotel).transform("mean") - y.mean()) ** 2).sum()
    same = X.apply(lambda row: "|".join(map(str, row)), axis=1) + "|" + hotel
    clash = y.groupby(same).agg(["size", "min", "max"])
    clash = clash[(clash["size"] > 1) & (clash["max"] > clash["min"])]
    q1, q3 = y.quantile([.25, .75])
    outside = data[(y < q1 - 1.5 * (q3 - q1)) | (y > q3 + 1.5 * (q3 - q1))]
    return {
        "rows": len(data), "hotels": int(hotel.nunique()),
        "districts": int(data.district.nunique()),
        "rows_per_district": data.district.fillna("unknown").value_counts().to_dict(),
        "rows_without_district": int(data.district.isna().sum()),
        "rows_per_hotel": hotel.value_counts().to_dict(),
        "venue_types": data.venue_type.value_counts().to_dict(),
        "price_basis": data.price_basis.value_counts().to_dict(),
        "price_min_median_max": [float(y.min()), float(y.median()), float(y.max())],
        "duplicate_rows": int(data.duplicated(["provider_name", "package_name", "menu_year",
                                               TARGET]).sum()),
        "missing_share": {c: round(float(X[c].isna().mean()), 4) for c in X.columns},
        "missing_target_rows": int(data[TARGET].isna().sum()),
        "between_hotel_share_of_variance": float(between / ((y - y.mean()) ** 2).sum()),
        "rows_with_identical_features_but_different_prices": int(clash["size"].sum()),
        "widest_such_gap": float((clash["max"] - clash["min"]).max()) if len(clash) else 0.0,
        "price_outliers_kept": int(len(outside)),
    }


def main():
    out, tables = {"_evaluation": {
        "seed": SEED,
        "primary_metric": "mean MAE across held-out hotels",
        "primary_split": "LeaveOneGroupOut by provider_name",
        "secondary_split": "GroupKFold(5) by provider_name",
        "data_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(
            (ROOT / "data" / "reference" / "real_hotel_wedding_packages.csv").read_bytes()
        ).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "catboost": catboost.__version__,
        "lightgbm": lightgbm.__version__,
    }}, []
    for label, add in [("collected", False), ("with_reference_rows", True)]:
        data = load_rows(add)
        info = {"diagnosis": diagnose(data)}
        for scheme, splitter in [("group_5_fold", GroupKFold(5)),
                                 ("leave_one_hotel_out", LeaveOneGroupOut())]:
            results, fold_hotels, table, selection = evaluate(data, splitter)
            info[scheme] = {"results": results, "folds": fold_hotels,
                            "nested_selection": selection}
            tables.append(table.assign(dataset=label, scheme=scheme))
            print(f"\n== {label} / {scheme} ({len(data)} rows, "
                  f"{data.provider_name.nunique()} hotels)")
            print(pd.DataFrame(results).T.sort_values("mean_MAE").round(2).to_string())
        out[label] = info
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "unseen_hotels.json").write_text(json.dumps(out, indent=2))
    pd.concat(tables).to_csv(REPORT_DIR / "unseen_hotels_predictions.csv", index=False)
    for label in ("collected", "with_reference_rows"):
        print(label, out[label]["diagnosis"])


if __name__ == "__main__":
    main()
