"""Train, test and save the model that prices a hotel it has never seen.

Training data: the observed hotel prices plus the evaluated venue-and-food table
(venue_food_data.py), about 5,700 rows.

Testing is on REAL hotels only, one at a time (leave-one-hotel-out):
  * the pricing rule that makes the evaluated rows is re-estimated WITHOUT the test hotel
  * the models train on those evaluated rows plus the observed rows of the other hotels
  * the test hotel's observed prices are never seen, directly or through the rule
So the score says how well the model prices a real hotel from other hotels' information.

Model choice uses only training data: grouped 3-fold cross-validation over the venues in the
training rows. Hyperparameters are fixed in advance (not tuned on the test hotels).

Run with:  python src/train.py
"""
import json
import hashlib
import platform
from datetime import date

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, KFold

import venue_food_data as vf
from evaluation import regression_metrics, select_final
from features import DATA_FILE, FEATURES, NUMERIC, ROOT, load_training_data
from modeling import SEED, CatBoostModel, LightGBMModel, LogTarget, SklearnModel, VotingModel
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
PUBLISHED = ROOT / "data" / "published" / "wedwise_venue_food_prices.csv"
MEMBERS = ("CatBoost", "LightGBM", "Random Forest")  # inside the voting ensemble
# The author chose CatBoost as the deployed model. The training-only rule picked the voting ensemble
# (inner scores 2,504 vs 2,505, a tie). CatBoost also had the lowest error on the test hotels, so
# its reported score is somewhat optimistic: the choice was made after seeing those scores.
FORCED_FINAL = "CatBoost"
FIXED_SETTINGS = {
    "Decision Tree": "max_depth 6, min_samples_leaf 20",
    "Random Forest": "200 trees, min_samples_leaf 5",
    "Gradient Boosting": "200 trees, depth 3, learning rate 0.1",
    "Extra Trees": "300 trees, min_samples_leaf 3",
    "CatBoost": "500 iterations, depth 4, learning rate 0.1, MAE loss",
    "LightGBM": "300 trees, 15 leaves, learning rate 0.05, min_child_samples 10, MAE loss",
    "all except Median": "learn log(price), then convert back"
}  # chosen in advance, not tuned


def factories():
    """Every model except the median learns the logarithm of the price (see LogTarget)."""
    return {
        "Median": lambda: SklearnModel(DummyRegressor(strategy="median")),
        "Linear Regression": lambda: LogTarget(SklearnModel(LinearRegression())),
        "Decision Tree": lambda: LogTarget(SklearnModel(DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=20, random_state=SEED))),
        "Random Forest": lambda: LogTarget(SklearnModel(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=2, random_state=SEED))),
        "Gradient Boosting": lambda: LogTarget(SklearnModel(GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.1, random_state=SEED))),
        "Extra Trees": lambda: LogTarget(SklearnModel(ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=3, n_jobs=2, random_state=SEED))),
        "CatBoost": lambda: LogTarget(CatBoostModel(depth=4, learning_rate=0.1, iterations=500)),
        "LightGBM": lambda: LogTarget(LightGBMModel(num_leaves=15, learning_rate=0.05,
                                                    n_estimators=300, min_child_samples=10)),
        "Voting ensemble": lambda: VotingModel([factories()[m]() for m in MEMBERS]),
    }


def training_rows(X, y, groups, held_out=None):
    """Observed rows of every hotel except `held_out`, plus evaluated rows made without it."""
    keep = np.ones(len(y), bool) if held_out is None else groups != held_out
    params = vf.calibrate(X[keep], y[keep], groups[keep])
    made = vf.generate(params)
    table = pd.concat([X[keep][FEATURES], made[FEATURES]], ignore_index=True)
    price = np.concatenate([y[keep], made.price_lkr.to_numpy()])
    venue = np.concatenate([groups[keep], made.venue.to_numpy()])
    return table, price, venue, params


def mean_venue_mae(y, predicted, venues):
    return float(np.mean([np.abs(y[venues == v] - predicted[venues == v]).mean()
                          for v in np.unique(venues)]))


def inner_scores(table, price, venue):
    """Grouped 3-fold score of every model on training rows only (mean venue MAE)."""
    predictions = {name: np.zeros(len(price)) for name in factories()}
    for train, test in GroupKFold(n_splits=3).split(table, price, venue):
        for name, make in factories().items():
            predictions[name][test] = make().fit(table.iloc[train], price[train]).predict(
                table.iloc[test])
    return {name: mean_venue_mae(price, p, venue) for name, p in predictions.items()}


def main():
    X, y, groups, raw = load_training_data()
    hotels = list(np.unique(groups))
    names = list(factories())
    print(f"{len(y)} observed prices from {len(hotels)} hotels")
    oof = {n: np.zeros(len(y)) for n in names}
    selected_oof = np.zeros(len(y))
    selected_by_hotel = {}

    for hotel in hotels:
        test = groups == hotel
        table, price, venue, _ = training_rows(X, y, groups, held_out=hotel)
        for name, make in factories().items():
            oof[name][test] = make().fit(table, price).predict(X[test][FEATURES])
        chosen, _ = select_final(inner_scores(table, price, venue))
        selected_oof[test] = oof[chosen][test]
        selected_by_hotel[hotel] = chosen
        print(f"  held out {hotel}: selected {chosen}")

    results = {}
    for name in names:
        results[name] = {**regression_metrics(y, oof[name]),
                         "mean_venue_MAE": mean_venue_mae(y, oof[name], groups),
                         "std_venue_MAE": float(np.std([
                             np.abs(y[groups == h] - oof[name][groups == h]).mean()
                             for h in hotels], ddof=1))}
    table_out = pd.DataFrame(results).T.sort_values("MAE")
    print("\nLeave-one-hotel-out results on real hotels\n", table_out.round(3))

    # Final model: all observed rows and the rule estimated from all of them.
    table, price, venue, params = training_rows(X, y, groups)
    scores = inner_scores(table, price, venue)
    rule_choice, selection = select_final(scores)
    chosen = FORCED_FINAL or rule_choice
    selection = {**selection, "rule_choice": rule_choice, "deployed_override": FORCED_FINAL,
                 "override_note": "Chosen by the author. The training-only rule picked "
                 f"{rule_choice} (a tie within 0.1%). The deployed model also had the lowest error on "
                 "the test hotels, so its test score is somewhat optimistic."}
    model = factories()[chosen]().fit(table, price)

    # Pattern recovery on evaluated rows: random row folds, optimistic by construction.
    random_pred = np.zeros(len(price))
    for train, test in KFold(n_splits=5, shuffle=True, random_state=SEED).split(table):
        random_pred[test] = factories()[chosen]().fit(table.iloc[train], price[train]).predict(
            table.iloc[test])

    importance = {}
    if hasattr(model, "contributions"):
        sample = table.sample(min(1500, len(table)), random_state=SEED)
        shap_values = np.abs(model.contributions(sample)[:, :-1]).mean(axis=0)
        importance = dict(sorted(zip(FEATURES, map(float, shap_values)),
                                 key=lambda kv: kv[1], reverse=True))
    training_only = regression_metrics(y, selected_oof)
    selected_oof = oof[chosen]   # the deployed model's own held-out hotel predictions
    abs_errors = np.abs(y - selected_oof)
    nested = regression_metrics(y, selected_oof)
    hotel_errors = [np.abs(y[groups == h] - selected_oof[groups == h]).mean() for h in hotels]
    nested["mean_venue_MAE"] = float(np.mean(hotel_errors))
    nested["std_venue_MAE"] = float(np.std(hotel_errors, ddof=1))

    info = {
        "trained_on": date.today().isoformat(),
        "seed": SEED,
        "dataset_file": str(DATA_FILE.relative_to(ROOT)),
        "published_dataset": str(PUBLISHED.relative_to(ROOT)),
        "dataset_version": "v1.0 (observed prices plus evaluated venue-and-food table)",
        "dataset_sha256": hashlib.sha256(PUBLISHED.read_bytes()).hexdigest(),
        "rows": int(len(price)),
        "observed_rows": int(len(y)),
        "evaluated_rows": int(len(price) - len(y)),
        "venues": int(len(set(venue))),
        "observed_hotels": len(hotels),
        "unverified_rows": int((raw.manually_verified == "no").sum()),
        "chosen_model": chosen,
        "results": results,
        "nested_selection": nested,
        "training_only_selection": {**training_only, "mean_venue_MAE": mean_venue_mae(
            y, np.array([oof[selected_by_hotel[g]][i] for i, g in enumerate(groups)]), groups)},
        "selected_by_venue": selected_by_hotel,
        "final_selection_cv_mean_venue_mae": scores[chosen],
        "final_selection_rule": selection,
        "random_kfold_chosen": regression_metrics(price, random_pred),
        "final_params": FIXED_SETTINGS,
        "calibration": {k: v for k, v in params.items() if k != "district"},
        "error_p80": float(np.quantile(abs_errors, 0.8)),
        "error_p80_definition": "80th percentile of absolute errors on real hotels held out "
                                "one at a time; descriptive only, not a calibrated interval",
        "beats_median_baseline": bool(
            chosen != "Median" and nested["MAE"] < results["Median"]["MAE"]),
        "mean_abs_shap": importance,
        "mean_abs_shap_unit": "log-price units (the models learn the logarithm of the price)",
        "mae_by_venue": {str(h): float(abs_errors[groups == h].mean()) for h in hotels},
        # Only districts with an observed price: the rest are assumptions in the evaluated rows.
        "districts": sorted(X.district.unique().tolist()),
        "numeric_ranges": {c: [float(table[c].min()), float(table[c].max())] for c in NUMERIC},
        "numeric_medians": {c: float(table[c].median()) for c in NUMERIC},
        "target_range": [float(price.min()), float(price.max())],
        "versions": {"python": platform.python_version(), "catboost": catboost.__version__,
                     "lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__},
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    table_out.round(3).to_csv(REPORT_DIR / "metrics.csv", index_label="model")
    pd.DataFrame({"venue": groups, "actual": y, **oof,
                  "selected_prediction": selected_oof}).to_csv(
        REPORT_DIR / "out_of_fold_predictions.csv", index=False)

    print(f"\nChosen model: {chosen}  (inner scores {scores})")
    print(f"Beats median baseline on real hotels: {info['beats_median_baseline']}")
    print(f"Evaluated rows, random 5-fold (optimistic): {info['random_kfold_chosen']}")


if __name__ == "__main__":
    main()
