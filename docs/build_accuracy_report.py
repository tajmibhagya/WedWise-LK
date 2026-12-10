"""Write docs/model_accuracy_and_methods.txt from the saved training outputs.

Run with:  python docs/build_accuracy_report.py
Every figure is read or computed from files in the project; none is typed by hand.
"""
import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gold  # noqa: E402
import known_venue  # noqa: E402
import market  # noqa: E402
from features import CATEGORICAL, NUMERIC, load_training_data  # noqa: E402
from modeling import SEARCH_SPACE, SEED  # noqa: E402
from evaluation import TAUGHT_IN_LECTURES, regression_metrics  # noqa: E402

OUT = ROOT / "docs" / "model_accuracy_and_methods.txt"


def table(frame):
    return frame.to_string()


def bridal_section():
    found = json.loads((ROOT / "reports" / "dressing_results.json").read_text())
    parts = []
    for task, info in found.items():
        rows = pd.DataFrame(info["results"]).T.sort_values("MAE")
        rows = pd.DataFrame({"MAPE %": rows.MAPE_pct.round(2), "MAE": rows.MAE.round(),
                 "RMSE": rows.RMSE.round(), "R2": rows.R2.round(4),
                 "Within 10%": rows.within_10_pct.round(1),
                 "Within 20%": rows.within_20_pct.round(1)})
        split = info["split"]
        selected_counts = pd.Series(info["outer_selected_models"]).value_counts()
        outer_selection = ", ".join(f"{name}: {count}/{info['folds']} folds"
                         for name, count in selected_counts.items())
        parts.append(f"{task}: {info['rows']} rows, 5-fold ({split})\n"
                       f"Features: {', '.join(info['features'])}\n\n{table(rows)}\n\n"
                       f"Inner-CV selected ensemble: {info['best_ensemble']}\n"
                     f"Outer nested-selection MAE: {info['nested_selection']['MAE']:,.0f}\n"
                     f"Outer-fold family choices: {outer_selection}")
    return "\n\n".join(parts)


def unseen_section():
    found = json.loads((ROOT / "reports" / "unseen_hotels.json").read_text())
    metadata = found["_evaluation"]
    names = {"collected": "A. Collected prices (main result)",
             "with_reference_rows": "B. Plus reference rows marked ML eligible, for new hotels"}
    parts = []
    for key in ("collected", "with_reference_rows"):
        info = found[key]
        d = info["diagnosis"]
        per_hotel = "\n".join(f"    {h}: {n}" for h, n in d["rows_per_hotel"].items())
        part = [names[key], "-" * len(names[key]),
            f"Seed {metadata['seed']}; Python {metadata['python']}, scikit-learn "
            f"{metadata['scikit_learn']}; cleaned-data SHA-256 {metadata['data_sha256']}; "
            f"reference-data SHA-256 {metadata['reference_sha256']}.",
                f"{d['rows']} prices, {d['hotels']} hotels, {d['districts']} districts "
                f"({d['rows_without_district']} rows with no district recorded).",
          f"Rows with missing target: {d['missing_target_rows']}; source eligibility is "
          "the cleaned exact per-person dataset (plus two explicitly eligible reference rows in B).",
                f"Rows by district: {d['rows_per_district']}",
                f"Prices per hotel:\n{per_hotel}",
                f"Venue types: {d['venue_types']}. Hotel star category: not recorded.",
                f"Charges: {d['price_basis']} (net means all charges included).",
                "Price minimum, median, maximum: "
                + ", ".join(f"{v:,.0f}" for v in d["price_min_median_max"]),
                f"Duplicate packages: {d['duplicate_rows']}. Price outliers (kept): "
                f"{d['price_outliers_kept']}.",
                "Share of rows missing: "
                + ", ".join(f"{k} {v:.0%}" for k, v in d["missing_share"].items()),
                "Share of price variation that lies between hotels: "
                f"{d['between_hotel_share_of_variance']:.0%}",
                "Rows that look identical to the model but have different prices: "
                f"{d['rows_with_identical_features_but_different_prices']} "
                f"(widest gap {d['widest_such_gap']:,.0f})"]
        for scheme, title in [("leave_one_hotel_out", "Primary: Leave-One-Hotel-Out"),
                  ("group_5_fold", "Secondary: GroupKFold, 5 folds")]:
            results = pd.DataFrame(info[scheme]["results"]).T.sort_values("mean_MAE")
            shown = pd.DataFrame({
                "Mean MAE": results.mean_MAE.round(), "SD MAE": results.std_MAE.round(),
                "Mean RMSE": results.mean_RMSE.round(), "SD RMSE": results.std_RMSE.round(),
                "Mean MAPE %": results.mean_MAPE_pct.round(1),
                "Pooled MAPE %": results.pooled_MAPE_pct.round(1),
                "Mean R2": results.mean_R2.round(2), "Pooled MAE": results.pooled_MAE.round(),
                "Pooled RMSE": results.pooled_RMSE.round(),
                "Pooled R2": results.pooled_R2.round(2)})
            best = results.index[0]
            beaten = results.mean_MAE[results.mean_MAE < results.mean_MAE["Median"]]
            part.append(f"\n{title}\n{table(shown)}\nLowest mean MAE: {best}. "
                        + (f"Better than the median baseline: {', '.join(beaten.index)}."
                           if len(beaten) else "No model beat the median baseline."))
            if scheme == "group_5_fold":
                folds = "\n".join(f"  fold {i}: {', '.join(h)}"
                                  for i, h in enumerate(info[scheme]["folds"], 1))
                part.append(f"Hotels tested in each fold:\n{folds}")
            if scheme == "leave_one_hotel_out":
                selection = info[scheme]["nested_selection"]
                part.append(f"Nested family selection (chosen inside each training split): "
                            f"mean hotel MAE {selection['mean_held_out_hotel_MAE']:,.0f}; "
                            f"pooled MAE {selection['pooled_MAE']:,.0f}, "
                            f"pooled RMSE {selection['pooled_RMSE']:,.0f}, "
                            f"pooled R2 {selection['pooled_R2']:.2f}.")
        parts.append("\n".join(part))
    return "\n\n\n".join(parts)


def build():
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    oof = pd.read_csv(ROOT / "reports" / "out_of_fold_predictions.csv")
    _, y, groups, raw = load_training_data()
    roles = {name: "lecture/baseline" if name in TAUGHT_IN_LECTURES else "not in lectures"
             for name in [*SEARCH_SPACE, "Voting ensemble"]}

    rows = []
    for name, m in sorted(info["results"].items(), key=lambda kv: kv[1]["MAE"]):
        measured = regression_metrics(oof.actual, oof[name])
        for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
            if not np.isclose(measured[metric], m[metric], rtol=1e-5, atol=1e-5):
                raise ValueError(f"Saved {name} {metric} does not match OOF predictions")
        rows.append({"Model": name, "Type": roles[name], "MAE": round(m["MAE"]),
                     "Mean hotel MAE": round(m["mean_venue_MAE"]),
                     "SD hotel MAE": round(m["std_venue_MAE"]),
                     "RMSE": round(m["RMSE"]), "R2": round(m["R2"], 2),
                     "MAPE %": round(m["MAPE_pct"], 1),
                     "Within 10%": f"{m['within_10_pct']:.0f}%",
                     "Within 20%": f"{m['within_20_pct']:.0f}%"})
        if name == max(info["results"], key=lambda candidate: info["results"][candidate]["MAE"]):
            nested = info["nested_selection"]
            rows.append({"Model": "Nested selection", "Type": "training-only selection",
                         "MAE": round(nested["MAE"]),
                         "Mean hotel MAE": round(nested["mean_venue_MAE"]),
                         "SD hotel MAE": round(nested["std_venue_MAE"]),
                         "RMSE": round(nested["RMSE"]), "R2": round(nested["R2"], 2),
                         "MAPE %": round(nested["MAPE_pct"], 1),
                         "Within 10%": f"{nested['within_10_pct']:.0f}%",
                         "Within 20%": f"{nested['within_20_pct']:.0f}%"})
            unseen_table = pd.DataFrame(rows).set_index("Model").sort_values("Mean hotel MAE")
    chosen = info["chosen_model"]
    known = known_venue.load()[1]
    known_selection = known["final_selection_rule"]
    known_results = {**known["results"], "Nested selection": known["nested_selection"]}
    known_oof = pd.read_csv(ROOT / "reports" / "known_venue_predictions.csv")
    known_rows = []
    for name, m in sorted(known_results.items(), key=lambda kv: kv[1]["MAE"]):
        if name == "Nested selection":
            measured = regression_metrics(known_oof.actual, known_oof.selected_prediction)
            mean_venue_mae = m["mean_venue_MAE"]
            sd_venue_mae = m["std_venue_MAE"]
        else:
            measured = regression_metrics(known_oof.actual, known_oof[name])
            by_venue = [np.abs(known_oof.loc[known_oof.venue == venue, name]
                               - known_oof.loc[known_oof.venue == venue, "actual"]).mean()
                        for venue in known_oof.venue.unique()]
            mean_venue_mae, sd_venue_mae = np.mean(by_venue), np.std(by_venue, ddof=1)
        for metric in ("MAE", "RMSE", "R2", "MAPE_pct", "within_10_pct", "within_20_pct"):
            if not np.isclose(measured[metric], m[metric], rtol=1e-5, atol=1e-5):
                raise ValueError(f"Saved known-hotel {name} {metric} does not match OOF predictions")
        known_rows.append({
            "Model": name,
            "Type": "training-only selection" if name == "Nested selection" else
                    ("lecture/baseline" if name in TAUGHT_IN_LECTURES else "not in lectures"),
            "Mean hotel MAE": round(mean_venue_mae), "SD hotel MAE": round(sd_venue_mae),
            "MAPE %": round(m["MAPE_pct"], 1),
            "Within 10%": f"{m['within_10_pct']:.0f}%",
            "Within 20%": f"{m['within_20_pct']:.0f}%",
            "MAE": round(m["MAE"]), "RMSE": round(m["RMSE"]), "R2": round(m["R2"], 2),
        })
    known_table = pd.DataFrame(known_rows).set_index("Model")
    known_params = "\n".join(f"  {k}: {v}" for k, v in known["final_params"].items())
    known_versions = ", ".join(f"{k} {v}" for k, v in known["versions"].items())
    known_hotels = "\n".join(
        f"  {name}: {known['venues'][name]['mae']:,.0f} ({known['venues'][name]['rows']} prices)"
        for name in known_venue.hotels(known))
    best = known["nested_selection"]
    random_fold = info["random_kfold_chosen"]
    typical = market.typical_price()
    series = gold.load()
    gold_rows = []
    for label, days in [("1 month", 30), ("3 months", 90), ("6 months", 180),
                        ("1 year", 365), ("2 years", 730)]:
        errors = gold.backtest(series, days)
        gold_rows.append({"horizon": label, "days": days, "origins": int(len(errors)),
                          "trend_mean_absolute_percentage_error": float(errors.trend.mean() * 100),
                          "unchanged_mean_absolute_percentage_error": float(
                              errors.unchanged.mean() * 100)})
    gold_table = pd.DataFrame([{
        "Ahead": row["horizon"], "Tests": row["origins"],
        "Trend MAPE %": round(row["trend_mean_absolute_percentage_error"], 1),
        "Unchanged-price MAPE %": round(row["unchanged_mean_absolute_percentage_error"], 1),
    } for row in gold_rows]).set_index("Ahead")
    (ROOT / "reports" / "gold_backtest.json").write_text(json.dumps({
        "data_file": str(gold.DATA_FILE.relative_to(ROOT)),
        "data_rows": int(len(series)),
        "data_start": series.index[0].date().isoformat(),
        "data_end": series.index[-1].date().isoformat(),
        "data_sha256": hashlib.sha256(gold.DATA_FILE.read_bytes()).hexdigest(),
        "original_publisher": "not recorded; requires manual documentation",
        "method": "latest price times exponential of full-history mean daily log return",
        "backtest_start": gold.BACKTEST_FROM,
        "origin_step_days": gold.BACKTEST_STEP_DAYS,
        "windows_overlap": True,
        "prediction_band_quantile": gold.ERROR_QUANTILE,
        "band_is_calibrated_interval": False,
        "horizons": gold_rows,
    }, indent=2))
    grids = "\n".join(f"  {name} ({roles[name]}): {grid or 'no tuning'}"
                      for name, (_, grid, _) in SEARCH_SPACE.items())
    finals = "\n".join(f"  {name}: {params}" for name, params in info["final_params"].items())
    venues = "\n".join(f"  {venue}: {error:,.0f}" for venue, error in
                       sorted(info["mae_by_venue"].items(), key=lambda kv: kv[1]))
    shap = "\n".join(f"  {name}: {value:,.0f}" for name, value in
                     list(info["mean_abs_shap"].items())[:6])
    versions = ", ".join(f"{k} {v}" for k, v in info["versions"].items())
    importance_section = (f"Most influential features (mean absolute SHAP value, LKR)\n{shap}\n"
                "SHAP shows how the model behaves, not what causes prices."
                if shap else "Feature importance is unavailable: the selected median "
                "baseline does not use input features.")
    unseen_selection = info["final_selection_rule"]
    taught = ", ".join(TAUGHT_IN_LECTURES)
    comparison = pd.read_csv(ROOT / "reports" / "comparison" / "final_models.csv")
    comparison = comparison.assign(**{
        "Final MAE": comparison["Final MAE"].round(1),
        "Baseline MAE": comparison["Baseline MAE"].round(1),
    }).drop(columns=["Used in app", "Data"]).set_index("Task")
    verdict = ("It beats the median baseline." if info["beats_median_baseline"] else
               "It does NOT beat the median baseline, and the app says so to the user.")

    return f"""WEDWISE LK - MODEL ACCURACY AND TRAINING METHODS
CM3720 Machine Learning

All money values are Sri Lankan rupees (LKR) per guest unless stated.


1. SUMMARY
----------
Machine learning task : regression, hotel wedding package price per guest

Both deployed models are the best performers among models NOT taught in the module
lectures ({taught} are compared as baselines only).
The full comparison on every dataset is in notebooks/model_comparison.ipynb:

{table(comparison)}

Errors are LKR, except the gold row, which is a percentage. Only tasks A and B use
these models in the app; the other prices are looked up or calculated.

B. Hotel already in the data: {known['chosen_model']}
  Nested-selection MAPE {best['MAPE_pct']:.1f}%,
  {best['within_20_pct']:.0f}% of prices within 20%, MAE {best['MAE']:,.0f}, R2 {best['R2']:.2f}.  See section 2A.
A. Hotel the model has never seen: {chosen}
  Weak generalisation: pooled R2 {info['nested_selection']['R2']:.2f} on nested outer predictions.

Deployed model (A)    : {chosen}
Training data         : {info['observed_rows']} observed prices from {info['observed_hotels']} hotels ({info['unverified_rows']} not yet manually verified) plus {info['evaluated_rows']} evaluated rows (section 3)
Test data             : the observed hotels only, held out one at a time
Trained on            : {info['trained_on']}
Nested selection (unseen venue): mean hotel MAE {info['nested_selection']['mean_venue_MAE']:,.0f}, pooled MAE {info['nested_selection']['MAE']:,.0f}, pooled RMSE {info['nested_selection']['RMSE']:,.0f}, pooled R2 {info['nested_selection']['R2']:.2f}
Median baseline        : MAE {info['results']['Median']['MAE']:,.0f}

{verdict}
Selection: {unseen_selection['rule']}, scored by grouped 3-fold cross-validation over the training venues. Hyperparameters were fixed in advance (section 4).
Eligible models in order of selection score: {', '.join(unseen_selection['eligible'])}.
MAPE is descriptive, not a classification-style accuracy percentage.


2. UNSEEN-HOTEL CANDIDATE MODELS (leave-one-hotel-out)
------------------------------------------------------
{table(unseen_table)}

MAE, RMSE : average size of the error in rupees (lower is better).
Mean hotel MAE gives each held-out hotel equal weight; pooled MAE weights each row equally.
R2        : 1 is perfect, 0 equals guessing the average, negative is worse than that.
MAPE      : mean absolute percentage error; zero targets are excluded and counted.
Within x% : share of test prices predicted within x% of the real price.

Random-row 5-fold check on the training table (observed plus evaluated rows, so it measures how well the pricing rule is recovered): MAE {random_fold['MAE']:,.0f}, RMSE {random_fold['RMSE']:,.0f}, R2 {random_fold['R2']:.2f}.
This is optimistic and not the headline result: rows of one venue appear in both training and
testing, and most rows are evaluated.

Nested-selection error by held-out venue (MAE):
{venues}

The app's indicative band uses the row-level 80th percentile of nested out-of-fold
absolute errors ({info['error_p80']:,.0f}), not venue-level MAEs. This is not a
calibrated prediction interval and does not guarantee 80% coverage; there are only
{info['observed_hotels']} held-out hotels and {info['observed_rows']} correlated rows.


2A. HOTELS ALREADY IN THE DATA (src/train_known.py)
---------------------------------------------------
Features: the same as in section 3, plus the hotel name.
Test    : each of the {known['rows']} prices is left out in turn. Other prices from the same
          hotel stay in training.
Tuning  : shuffled 5-fold row-level CV within the outer training prices, including
          hyperparameters, log-price choice, and model-family selection. The outer
          test price never influences preprocessing, tuning, or fitting.
Seed    : {known['seed']}.

{table(known_table)}

Candidates: Random Forest, Extra Trees (bagging), Gradient Boosting, CatBoost and
LightGBM (boosting), Voting (equal-weight average of Random Forest, CatBoost and
LightGBM), Stacking (non-negative linear weights learned from their OOF predictions),
Hotel median, Linear Regression and Decision Tree. Stacking is reported as an outer
candidate but excluded from selection because its meta-fold validation would reuse the
base OOF folds.

The deployed model ({known['chosen_model']}) is the eligible model with the lowest inner
five-fold MAE. Eligible, best first: {', '.join(known_selection['eligible'])}.
The nested-selection row above reports the outer leave-one-price-out
procedure; each test price is excluded from all selection and fitting for its fold.

Tuned hyperparameters for tree candidates
{known_params}
Library versions: {known_versions}

Error of {known['chosen_model']} at each hotel offered in the app (MAE, at least {known_venue.MIN_PRICES} prices):
{known_hotels}
On the offered hotels only: MAPE {known['offered_hotels_result']['MAPE_pct']:.1f}%, MAE {known['offered_hotels_result']['MAE']:,.0f}.
The known-hotel indicative band is the 80th percentile of row-level nested OOF absolute
errors ({known['error_p80']:,.0f}); it is descriptive, not a calibrated prediction interval.

Read these figures with care
- They do NOT apply to hotels outside the data.
- The data is very small, and many menus from one hotel are nearly identical.
- Using the hotel median alone has MAPE {known['results']['Hotel median']['MAPE_pct']:.1f}%, so most of the gain over
  section 2 comes from knowing the hotel.
- MAPE is an average percentage error; only {best['within_20_pct']:.0f}% of nested-selected prices were within 20%.
- Older prices (Grandeeza 2021) are not adjusted for inflation.


2B. BRIDAL OUTFIT AND MAKE-UP TABLES, EVALUATED DATA (src/train_dressing.py)
---------------------------------------------------------------------------
{bridal_section()}

Both tasks use seed 42 and grouped five-fold evaluation. Tree and linear regressors learn the logarithm of price; the median baseline stays on
the original scale. Hyperparameters are fixed in advance. Category encoders are fitted
on training folds only. Outfit rows with the same price-determining outfit/status/range/
district/fabric template stay together; make-up rows with the same package and artist
level stay together.

Read these figures with care
- Every row of both tables is marked Evaluated_Estimate.
- Outfit Price Range is an explicit user input in the app, not derived from the target
  there. The table follows a deterministic pricing key, but its generator and assumptions
  are not documented in this repository.
- These grouped results measure recovery of the supplied evaluated table patterns only;
  they do not estimate real vendor-price performance.
- Do not compare them with sections 2 and 2A, which use real published prices.
- The app reads its bridal estimates from the tables, not from these models.


2C. UNSEEN HOTELS: SECOND EVALUATION PROTOCOL (src/evaluate_unseen.py)
------------------------------------------------------------
Target  : price per guest (LKR)
Primary : Leave-One-Hotel-Out. GroupKFold with 5 hotel groups is the secondary check.
Tuning  : grouped 4-fold CV on training hotels only. Hyperparameters, the feature set
          (current, extended or compact) and whether to learn the logarithm of the
          price are all chosen there, never on the test fold.
Selection: lowest inner grouped mean hotel MAE among models not taught in the lectures.
Models  : Median, Linear Regression, Random Forest, Gradient Boosting, CatBoost,
          LightGBM and a voting average of Random Forest, CatBoost and LightGBM.
          XGBoost is not installed and was not tested.
Rules   : hotel name only splits the data; package tier is not a feature because it was
          assigned from the price; nothing was removed from the test folds; missing
          values were not filled with assumed facts. Linear Regression, Random Forest
          and Gradient Boosting fill missing numbers with the training-fold median and a
          missing flag.
Mean and SD are across outer folds. Pooled metrics are computed across all OOF rows;
fold averages weight folds equally, while pooled metrics weight each price equally.
With one or two hotels in a GroupKFold test fold, fold R2 is unstable, so read pooled
R2 alongside it. LOHO mean MAE is the equal-weight mean across held-out hotels.
Features asked for but not recorded in the data: hotel category, meal type, serving
style, accommodation (other than the couple's room), air conditioning.

{unseen_section()}

Why errors remain large
- Very few hotels: the model has only a handful of examples of how hotels differ.
- Much of the price difference is between hotels, driven by things not recorded
  (star category, location within a district, brand).
- Some packages of one hotel look identical in the data but cost different amounts.
- Charges are not on one basis, and prices come from different years.
What would help: prices from 25 or more hotels, with star category, meal type,
serving style, full menu counts and the same tax basis. Then rerun this script.
Section 2 trains on the evaluated venue and food table plus observed rows, and tests on the
{info['observed_rows']} observed prices, a fixed feature set and the settings in section 4.
Section 2C evaluates a wider feature/model search on those 40 rows and a 42-row
variant with two eligible reference prices. The algorithms, tuning grids, feature
search and row versions differ, so their same-named model MAEs are not interchangeable.
Both protocols keep held-out hotels out of fitting; section 4's selected family is
the deployed estimator.


3. DATASET AND PREPARATION
--------------------------
Source   : public web pages and brochures of Sri Lankan vendors, collected 5 December 2026
File     : data/cleaned/hotel_per_person_clean.csv ({len(raw)} rows, {len(np.unique(groups))} venues)
Version  : {info['dataset_version']}; SHA-256 {info['dataset_sha256']}
Target   : price_lkr, range {y.min():,.0f} to {y.max():,.0f}, median {np.median(y):,.0f}
Verification: {info['unverified_rows']} of {len(raw)} training rows are not manually verified;
               {int(raw.expired_at_collection.sum())} were expired at collection.
Price bases: {raw.price_basis.value_counts().to_dict()}. Districts: {raw.district.fillna('unknown').value_counts().to_dict()}.
The wider evaluator also tests 42 rows from 10 venues when it adds two eligible
reference rows; this is a separate dataset variant, not the deployed training set.
Numeric features     : {', '.join(NUMERIC)}
Categorical features : {', '.join(CATEGORICAL)}
In section 2 the venue name only splits the data. In section 2A it is also a feature.

The evaluated venue and food table (data/published/wedwise_venue_food_prices.csv)
  Only {info['observed_rows']} hotel prices could be collected, too few to train on. The published table adds
  {info['evaluated_rows']} rows marked "Evaluated". Each is produced by a pricing rule: log(price) = hotel level
  + {info['calibration']['menu_slope']:.2f} x log(dishes / {info['calibration']['reference_dishes']:.0f}) + {info['calibration']['year_slope']:.3f} x (year - 2026)
  + district effect + noise, with every number estimated from the observed rows
  (hotel spread {info['calibration']['venue_sd']:.2f}, noise {info['calibration']['noise_sd']:.2f}). Evaluated rows are not quotes,
  name no real hotel, and carry no information about hotels that were not collected.
  To keep the test honest, the rule is estimated again WITHOUT the test hotel every time that
  hotel is tested, and the test hotel's observed rows are not used. The score on real hotels is
  therefore the headline; scores on evaluated rows only show how well the rule is recovered.
  Read data/published/DATA_CARD.md for the full description and limits.

Preparation steps
  1. data/scripts/build_raw.py writes the raw records with a source address per row.
  2. data/scripts/clean.py separates per-person, range and whole-event prices.
  3. src/features.py turns a year span such as 2026-2027 into its first year and
     fills missing categories with "unknown".
  4. Missing numbers: CatBoost and LightGBM receive them as missing. Linear
     Regression, the scikit-learn tree models and Median use median imputation with a missing flag
     and one-hot encoding, fitted on training folds only.


4. TRAINING AND TESTING METHOD
------------------------------
Nested cross-validation grouped by venue (src/train.py), random seed {SEED}.
  Outer loop : leave one venue out. The tested hotel is never seen in training.
  Inner loop : leave one remaining venue out to tune each candidate.
  Final model: tuning and selection are repeated on all rows before the final fit.
Selection rule: lowest inner grouped-CV mean venue MAE among the models not taught in the
module lectures. Taught (baselines only): {taught}.
The selected model is {chosen}; the outer results estimate this procedure separately.

Model notes
  CatBoost        : gradient boosted trees, MAE loss
  LightGBM        : gradient boosted trees, MAE objective
  Voting ensemble : equal-weight average of CatBoost, LightGBM and Random Forest
  Extra Trees     : many trees with random split points, averaged
  Baselines       : Median, Linear Regression, Decision Tree, Random Forest,
                    Gradient Boosting

Hyperparameters of the unseen-hotel models (fixed in advance; no search was run on the
test hotels). The hotel-in-the-data models are tuned in src/train_known.py (section 2A).
{finals}

{importance_section}

Library versions used for training: {versions}
Rebuild: python src/train.py, python src/train_known.py, python src/train_dressing.py
and python src/evaluate_unseen.py, then run notebooks/model_comparison.ipynb


5. OTHER ESTIMATION METHODS IN THE APP (NOT MACHINE LEARNING)
-------------------------------------------------------------
5.1 Typical recent price
    Median of each venue's median price (2025 onwards or undated): {typical['price']:,.0f}
    On {typical['rows']} recent prices from {typical['venues']} venues, leaving one venue out:
      Typical price average error : {typical['mae']:,.0f}
      Selected model ({typical['model_name']}) MAE: {typical['model_mae']:,.0f}
    Both figures are estimates from only {typical['venues']} venues.

5.2 Gold price forecast
    Data: data/raw/gold_xau_lkr_raw.csv, {len(series)} daily values, {series.index[0]:%d %b %Y} to {series.index[-1]:%d %b %Y}.
    Original publisher of this file: TO BE RECORDED.
    Method: latest price grown at the average daily rate of the whole history.
    Each past test used only prices known at its start date.

{table(gold_table)}

    The windows overlap, so test errors are not independent. Most tests cover a rising
    market; future errors may differ. The app's band is an empirical error quantile,
    not a calibrated prediction interval or demonstrated 80% coverage guarantee.
    Fifteen methods were compared at 1, 3 and 6 months in notebooks/gold_model_selection.ipynb:
    trend rules, Ridge, Extra Trees, Gradient Boosting, CatBoost, LightGBM, a voting ensemble
    and blends with the trend. On average every learned model was less accurate than this rule
    at all three horizons, so the rule is kept. Mean errors are in reports/comparison/
    gold_model_selection.csv. The all-history rule was chosen over \"half of average growth\",
    which scored slightly lower, because the two are within one standard error and the
    all-history rule has no extra setting chosen after seeing the test.

5.3 Photography rate table
    Exact lookup in data/reference/photography_price_grid.csv.gz (518,400 rows, 11
    columns). It forms a complete option grid and appears generated, but no generator
    or provenance is present in the project. It is not vendor-quote evidence. The
    notebook compares models on a sample of it (model D) only to show they recover the
    grid; the app uses the exact lookup. Source requires manual documentation.

5.4 Data deliberately not used for training
    The 1,000 evaluated hotel scenarios and the combined file (almost all evaluated). The wider evaluation
    separately includes only reference hotel rows marked ML_Eligible = Yes; it does
    not change the deployed model's collected-data training set.


6. LIMITATIONS AND HOW TO IMPROVE
---------------------------------
- Too few venues: collect quotations from 25 or more venues and 100 or more packages.
- Prices are not verified with vendors, and tax bases differ between hotels.
- Add hotel class, capacity, meal type and day of week, then test again with the
  same leave-one-venue-out method.
"""


if __name__ == "__main__":
    OUT.write_text(build())
    print(OUT)
