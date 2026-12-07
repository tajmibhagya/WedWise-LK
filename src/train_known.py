"""Tune, evaluate and save models for hotels that are in the data.

Nested cross-validation:
  outer loop  leave one price out (other prices of the same hotel stay in training)
  inner loop  5-fold on the remaining prices, to choose hyperparameters and whether to
              predict the logarithm of the price, and to learn the stacking weights
The outer test price never influences its own model.

Run with:  python src/train_known.py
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
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, ParameterGrid

from evaluation import regression_metrics, select_final
from features import DATA_FILE, ROOT
from known_venue import (MIN_PRICES, MODEL_DIR, SEED, VENUE, Ensemble, HotelMedian, Model,
                         training_table)

GRIDS = {
    "Random Forest": {"log": [False, True], "min_samples_leaf": [1, 3], "max_features": [0.5, 1.0]},
    "CatBoost": {"log": [False, True], "depth": [2, 4], "learning_rate": [0.05, 0.1]},
    "LightGBM": {"log": [False, True], "num_leaves": [3, 7], "learning_rate": [0.03, 0.1]},
    "Extra Trees": {"log": [False, True], "min_samples_leaf": [1, 3], "max_features": [0.5, 1.0]},
    "Gradient Boosting": {"log": [False, True], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
    "Decision Tree": {"log": [False, True], "max_depth": [3, 5], "min_samples_leaf": [1, 3]},
}
MEMBERS = ["Random Forest", "CatBoost", "LightGBM"]  # inside the voting and stacking ensembles
ENSEMBLES = ["Random Forest", "Gradient Boosting", "Extra Trees", "CatBoost", "LightGBM",
             "Voting ensemble", "Stacking ensemble"]
BASELINES = ["Hotel median", "Linear Regression", "Decision Tree"]


def tune(kind, X, y):
    """Best parameters by inner CV, OOF predictions, and per-fold MAEs."""
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X))
    best = None
    for params in ParameterGrid(GRIDS[kind]):
        pred = np.zeros(len(y))
        fold_mae = []
        for tr, te in folds:
            pred[te] = Model(kind, **params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            fold_mae.append(float(np.abs(pred[te] - y[te]).mean()))
        error = float(np.mean(fold_mae))
        if best is None or error < best[0]:
            best = (error, params, pred, fold_mae)
    return best[1], best[2], best[3]


def fit_all(X, y):
    """Fit candidates and return training-only OOF predictions for family selection."""
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X))
    tuned = {kind: tune(kind, X, y) for kind in GRIDS}
    members = {kind: Model(kind, **tuned[kind][0]).fit(X, y) for kind in GRIDS}
    base_oof = np.column_stack([tuned[kind][1] for kind in MEMBERS])
    stack = LinearRegression(positive=True).fit(
        base_oof, y)
    models = dict(members)
    voters = [members[kind] for kind in MEMBERS]
    models["Voting ensemble"] = Ensemble(voters, [1 / 3] * 3)
    models["Stacking ensemble"] = Ensemble(voters, stack.coef_.tolist(),
                                           float(stack.intercept_))
    models["Hotel median"] = HotelMedian().fit(X, y)
    models["Linear Regression"] = Model("Linear Regression").fit(X, y)

    inner_oof = {kind: tuned[kind][1] for kind in GRIDS}
    inner_oof["Voting ensemble"] = base_oof.mean(axis=1)
    inner_oof["Hotel median"] = np.zeros(len(y))
    inner_oof["Linear Regression"] = np.zeros(len(y))
    unit_scores = {kind: tuned[kind][2] for kind in GRIDS}
    unit_scores["Voting ensemble"] = []
    unit_scores["Hotel median"] = []
    unit_scores["Linear Regression"] = []
    for train, test in folds:
        inner_oof["Hotel median"][test] = HotelMedian().fit(
            X.iloc[train], y[train]).predict(X.iloc[test])
        inner_oof["Linear Regression"][test] = Model("Linear Regression").fit(
            X.iloc[train], y[train]).predict(X.iloc[test])
        unit_scores["Hotel median"].append(float(
            np.abs(inner_oof["Hotel median"][test] - y[test]).mean()))
        unit_scores["Linear Regression"].append(float(
            np.abs(inner_oof["Linear Regression"][test] - y[test]).mean()))
        unit_scores["Voting ensemble"].append(float(
            np.abs(inner_oof["Voting ensemble"][test] - y[test]).mean()))

    scores = {name: float(np.mean(values)) for name, values in unit_scores.items()}
    chosen, selection = select_final(scores)
    return models, {kind: tuned[kind][0] for kind in GRIDS}, inner_oof, scores, unit_scores, \
        chosen, selection


def one_fold(X, y, i):
    keep = np.arange(len(y)) != i
    models, _, _, _, _, chosen, _ = fit_all(X[keep], y[keep])
    predictions = {name: float(model.predict(X.iloc[[i]])[0])
                   for name, model in models.items()}
    return predictions, predictions[chosen], chosen


def main():
    X, y, _ = training_table()
    folds = Parallel(n_jobs=-1)(delayed(one_fold)(X, y, i) for i in range(len(y)))
    oof = pd.DataFrame([result[0] for result in folds])
    selected_oof = np.asarray([result[1] for result in folds])
    selected_by_price = [result[2] for result in folds]
    candidates = ENSEMBLES + BASELINES
    results = {name: regression_metrics(y, oof[name].to_numpy()) for name in candidates}
    models, params, final_inner_oof, final_scores, final_unit_scores, chosen, final_selection = fit_all(X, y)
    venue = X[VENUE].to_numpy()
    venue_mae = [np.abs(y[venue == name] - selected_oof[venue == name]).mean()
                 for name in np.unique(venue)]
    nested_results = {**regression_metrics(y, selected_oof),
                      "mean_venue_MAE": float(np.mean(venue_mae)),
                      "std_venue_MAE": float(np.std(venue_mae, ddof=1))}
    errors = np.abs(y - selected_oof)
    counts = pd.Series(venue).value_counts()
    offered = np.isin(venue, counts[counts >= MIN_PRICES].index)
    info = {
        "trained_on": date.today().isoformat(), "rows": int(len(y)),
        "seed": SEED,
        "dataset_file": str(DATA_FILE.relative_to(ROOT)),
        "dataset_version": "v0.2 (data card)",
        "dataset_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "catboost": catboost.__version__, "lightgbm": lightgbm.__version__},
        "chosen_model": chosen, "results": results, "nested_selection": nested_results,
        "selection_exclusions": {
            "Stacking ensemble": "reported as an outer-fold candidate, excluded from family selection because its meta-fold validation reuses base OOF folds",
        },
        "selected_by_price": pd.Series(selected_by_price).value_counts().to_dict(),
        "final_inner_selection_mae": final_scores[chosen],
        "final_selection_rule": final_selection,
        "final_params": params,
        "stacking_weights": models["Stacking ensemble"].weights,
        "error_p80": float(np.quantile(errors, 0.8)),
        "error_p80_definition": "80th percentile of row-level absolute nested-OOF errors; descriptive only, not a calibrated prediction interval",
        "offered_hotels_result": regression_metrics(y[offered], selected_oof[offered]),
        "venues": {str(v): {"rows": int((venue == v).sum()),
                            "mae": float(errors[venue == v].mean())} for v in np.unique(venue)},
    }
    joblib.dump(models[chosen], MODEL_DIR / "known_venue.joblib")
    (MODEL_DIR / "known_venue_info.json").write_text(json.dumps(info, indent=2))
    oof.assign(venue=venue, actual=y, selected_prediction=selected_oof,
               selected_model=selected_by_price).to_csv(
        ROOT / "reports" / "known_venue_predictions.csv", index=False)
    print(pd.DataFrame(results).T.round(2).to_string())
    print("Nested selection:", chosen, nested_results)
    print("Final model:", chosen, "| offered hotels:", info["offered_hotels_result"])


if __name__ == "__main__":
    main()
