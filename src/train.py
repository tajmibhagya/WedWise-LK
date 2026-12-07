"""Tune, evaluate and save the model.

Evaluation is nested cross-validation grouped by venue:
  outer loop  leave one venue out (the test venue is never seen)
  inner loop  grouped 4-fold on the remaining venues, to choose hyperparameters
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
from sklearn.model_selection import KFold, LeaveOneGroupOut, ParameterGrid

from evaluation import regression_metrics, select_final
from features import DATA_FILE, FEATURES, NUMERIC, ROOT, load_training_data
from modeling import SEARCH_SPACE, SEED, VotingModel

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def tune(factory, grid, X, y, groups):
    """Return best parameters, mean venue MAE, and their grouped OOF predictions."""
    candidates = list(ParameterGrid(grid))
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    scores, predictions, unit_scores = [], [], []
    for params in candidates:
        predicted = np.zeros(len(y))
        for tr, te in folds:
            predicted[te] = factory(**params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        venue_mae = [np.abs(y[groups == venue] - predicted[groups == venue]).mean()
                     for venue in np.unique(groups)]
        scores.append(float(np.mean(venue_mae)))
        predictions.append(predicted)
        unit_scores.append(venue_mae)
    best = int(np.argmin(scores))
    return candidates[best], scores[best], predictions[best], unit_scores[best]


def build(name, params):
    """Create an unfitted model. `params` maps model name to its chosen parameters."""
    if name == "Voting ensemble":
        return VotingModel([build(n, params) for n in ("CatBoost", "LightGBM", "Random Forest")])
    return SEARCH_SPACE[name][0](**params.get(name, {}))


def metrics(y_true, y_pred):
    return regression_metrics(y_true, y_pred)


def select_by_cv(X, y, groups):
    """Tune every family on grouped inner folds and score the voting ensemble."""
    tuned = {name: tune(factory, grid, X, y, groups)
             for name, (factory, grid, _) in SEARCH_SPACE.items()}
    params = {name: found[0] for name, found in tuned.items()}
    scores = {name: found[1] for name, found in tuned.items()}
    unit_scores = {name: found[3] for name, found in tuned.items()}
    voting_oof = np.mean([tuned[name][2] for name in
                          ("CatBoost", "LightGBM", "Random Forest")], axis=0)
    unit_scores["Voting ensemble"] = [
        np.abs(y[groups == venue] - voting_oof[groups == venue]).mean()
        for venue in np.unique(groups)
    ]
    scores["Voting ensemble"] = float(np.mean(unit_scores["Voting ensemble"]))
    chosen, selection = select_final(scores)
    return params, scores, chosen, selection


def main():
    X, y, groups, raw = load_training_data()
    print(f"{len(y)} rows from {len(set(groups))} venues")
    names = list(SEARCH_SPACE) + ["Voting ensemble"]
    oof = {n: np.zeros(len(y)) for n in names}
    selected_oof = np.zeros(len(y))
    selected_by_venue = {}

    for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        Xtr, ytr, gtr = X.iloc[tr], y[tr], groups[tr]
        params, inner_scores, selected, selection = select_by_cv(Xtr, ytr, gtr)
        for name in names:
            oof[name][te] = build(name, params).fit(Xtr, ytr).predict(X.iloc[te])
        selected_oof[te] = oof[selected][te]
        selected_by_venue[str(groups[te][0])] = selected
        print(f"  fold {fold}: held out {groups[te][0]} (inner-selected {selected})")

    results = {}
    for name in names:
        venue_mae = [np.abs(y[groups == venue] - oof[name][groups == venue]).mean()
                     for venue in np.unique(groups)]
        results[name] = {**metrics(y, oof[name]),
                         "mean_venue_MAE": float(np.mean(venue_mae)),
                         "std_venue_MAE": float(np.std(venue_mae, ddof=1))}
    table = pd.DataFrame(results).T.sort_values("MAE")
    print("\nLeave-one-venue-out results\n", table.round(3))

    final_params, final_selection_scores, chosen, final_selection = select_by_cv(X, y, groups)
    model = build(chosen, final_params).fit(X, y)

    # Random row folds are only an optimistic diagnostic; selection remains training-only.
    random_pred = np.zeros(len(y))
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=SEED).split(X):
        params, scores, fold_model, _ = select_by_cv(X.iloc[tr], y[tr], groups[tr])
        random_pred[te] = build(fold_model, params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])

    if hasattr(model, "contributions"):
        shap_values = np.abs(model.contributions(X)[:, :-1]).mean(axis=0)
        importance = dict(sorted(zip(FEATURES, map(float, shap_values)),
                                 key=lambda kv: kv[1], reverse=True))
    else:
        importance = {}
    abs_errors = np.abs(y - selected_oof)
    nested_metrics = metrics(y, selected_oof)
    nested_metrics["mean_venue_MAE"] = float(np.mean([
        np.abs(y[groups == venue] - selected_oof[groups == venue]).mean()
        for venue in np.unique(groups)
    ]))
    nested_metrics["std_venue_MAE"] = float(np.std([
        np.abs(y[groups == venue] - selected_oof[groups == venue]).mean()
        for venue in np.unique(groups)
    ], ddof=1))

    info = {
        "trained_on": date.today().isoformat(),
        "seed": SEED,
        "dataset_file": str(DATA_FILE.relative_to(ROOT)),
        "dataset_version": "v0.2 (data card)",
        "dataset_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "rows": int(len(y)),
        "venues": int(len(set(groups))),
        "unverified_rows": int((raw.manually_verified == "no").sum()),
        "chosen_model": chosen,
        "results": results,
        "nested_selection": nested_metrics,
        "selected_by_venue": selected_by_venue,
        "final_selection_cv_mean_venue_mae": final_selection_scores[chosen],
        "final_selection_rule": final_selection,
        "random_kfold_chosen": metrics(y, random_pred),
        "final_params": {n: p for n, p in final_params.items() if p},
        "error_p80": float(np.quantile(abs_errors, 0.8)),
        "error_p80_definition": "80th percentile of row-level absolute nested-OOF errors; descriptive only, not a calibrated prediction interval",
        "beats_median_baseline": bool(
            chosen != "Median" and nested_metrics["MAE"] < results["Median"]["MAE"]),
        "mean_abs_shap": importance,
        "mae_by_venue": {str(v): float(abs_errors[groups == v].mean()) for v in np.unique(groups)},
        "districts": sorted(X.district.unique().tolist()),
        "numeric_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in NUMERIC},
        "numeric_medians": {c: float(X[c].median()) for c in NUMERIC},
        "target_range": [float(y.min()), float(y.max())],
        "versions": {"python": platform.python_version(), "catboost": catboost.__version__,
                     "lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__},
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    table.round(3).to_csv(REPORT_DIR / "metrics.csv", index_label="model")
    pd.DataFrame({"venue": groups, "actual": y, **oof,
                  "selected_prediction": selected_oof}).to_csv(
        REPORT_DIR / "out_of_fold_predictions.csv", index=False)

    print(f"\nChosen model: {chosen}")
    print(f"Beats median baseline: {info['beats_median_baseline']}")
    print(f"Random 5-fold (optimistic): {info['random_kfold_chosen']}")


if __name__ == "__main__":
    main()
